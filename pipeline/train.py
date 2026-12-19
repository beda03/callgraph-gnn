"""
Train and evaluate the two rankers of model.py with cross-validation.

    python pipeline/train.py --work ~/dl_work/v2 --candidates <run> --embeddings <run> --baselines <run> --name step4-models

Per rotation (test = fold f, validation = f + 1, training = the rest) and model:
  1. tune   every setting of ``GRID`` with the first seed; the epoch and the
            setting with the best validation Top-1 (then MRR) win
  2. final  the chosen setting with every seed of ``SEEDS``; the prediction is
            the mean of their probabilities
Only after step 1 is done for both models and all rotations is a test fold
predicted, once. Training sites: unresolved sites of the training projects,
test code included (configuration B), and their library-only sites, where
"none of these" is right.

Output, in the run directory: ``tuning.json`` (validation results of every
setting), ``predictions-{text,gnn}.jsonl``, ``model-*.pt``, ``report.md`` and
``report.json`` (with the rule baselines, from their saved predictions).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import embed
import evaluate
import features
import numpy as np
import runs
import torch
from dataset import CONFIGS, fold_split
from model import ProjectData, Ranker, batch, listwise_loss, probabilities

MODELS = {'text': 0, 'gnn': 2}          # name → GraphSAGE layers
BASELINES = ('name', 'pycg', 'pycg+name')
REFERENCE = 'pycg+name'
GRID = tuple({'lr': lr, 'dropout': d} for lr in (1e-3, 3e-4) for d in (.2, .5))
SEEDS = (13, 14, 15)
CONFIG = 'B'
EPOCHS, PATIENCE, SITES_PER_STEP, CANDIDATES, WEIGHT_DECAY = 15, 4, 256, 64, .01
Probabilities = dict[str, dict[str, np.ndarray]]        # project → site id → one per candidate
Top1 = Callable[[Probabilities], tuple[float, float]]


# ── data ──────────────────────────────────────────────────────────────────

def load(work: Path, candidates_run: Path, embeddings_run: Path, device: str) -> dict[str, ProjectData]:
    """Every project: its inputs (features.py, embed.py) and, apart, which candidates are right."""
    with open(work / 'dataset' / 'cv_examples.jsonl', encoding='utf-8') as f:
        examples = {(e['project'], e['site_id']): e for e in map(json.loads, f)}
    vectors, rows = embed.load(embeddings_run)

    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype).to(device)
    out = {}
    for p in features.projects(work, candidates_run):
        row, sites, kind, right = rows[p.name], [], [], []
        for s in p.sites:
            e = examples.get((p.name, s.site_id))
            k = e['site_class'] if e else 'library'
            if k != 'library' and k not in CONFIGS[CONFIG]:
                continue
            labels = {p.graph.index[i] for i in e['labels']} if e else set()
            sites.append(s)
            kind.append(k)
            right.append(np.isin(s.candidates, list(labels)))
        out[p.name] = ProjectData(
            name=p.name, site_ids=[s.site_id for s in sites], node_ids=p.graph.ids,
            text=tensor(vectors[[row['nodes'][i] for i in p.graph.ids]]), numbers=tensor(p.graph.node_features()),
            edges={t: tensor(e, torch.long) for t, e in p.graph.edges.items()},
            site_text=tensor(vectors[[row['sites'][s.site_id] for s in sites]]),
            site_features=tensor(np.stack([s.site for s in sites])),
            caller=np.array([s.caller for s in sites]),
            ptr=np.cumsum([0] + [len(s.candidates) for s in sites]),
            candidates=np.concatenate([s.candidates for s in sites]),
            pairs=np.concatenate([s.pairs for s in sites]).astype(np.float16),
            right=np.concatenate(right), kind=np.array(kind))
    return out


# ── training ──────────────────────────────────────────────────────────────

def fit(training: list[ProjectData], validation: list[ProjectData], setting: dict, seed: int,
        top1: Top1) -> tuple[Ranker, list[dict]]:
    """Train, keeping the weights of the epoch with the best validation (Top-1, MRR)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    first = training[0]
    net = Ranker(first.text.shape[1], first.numbers.shape[1], setting['layers'], setting['dropout']).to(first.text.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=setting['lr'], weight_decay=WEIGHT_DECAY)
    usable = [p.trainable() for p in training]
    history: list[dict] = []
    weights, best_epoch = {}, 0
    for epoch in range(EPOCHS):
        start, net = time.monotonic(), net.train()
        steps = [(p, part) for p, sites in zip(training, usable) if len(sites)
                 for part in np.array_split(rng.permutation(sites), -(-len(sites) // SITES_PER_STEP))]
        losses = []
        for i in rng.permutation(len(steps)):
            p, sites = steps[i]
            b = batch(p, sites, CANDIDATES, rng)
            loss = listwise_loss(*net(p, net.nodes(p), b), b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        score = top1(predict(net, validation, library=False))
        history.append({'epoch': epoch, 'loss': torch.stack(losses).mean().item(), 'top1': score[0], 'mrr': score[1],
                        'seconds': round(time.monotonic() - start, 1)})
        if best([(h['top1'], h['mrr']) for h in history]) == epoch:
            weights, best_epoch = {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(weights)
    return net, history


def best(scores: list[tuple[float, float]]) -> int:
    """Highest Top-1, then MRR, then the first."""
    return max(range(len(scores)), key=lambda i: (*scores[i], -i))


def predict(net: Ranker, projects: list[ProjectData], library: bool = True) -> Probabilities:
    """For the evaluation sites (src), and the library-only ones unless told otherwise."""
    out = {}
    for p in projects:
        sites = np.flatnonzero((p.kind == 'main') | (library & (p.kind == 'library')))
        probs = probabilities(net, p, sites) if len(sites) else []
        out[p.name] = {p.site_ids[i]: x for i, x in zip(sites, probs)}
    return out


def average(several: list[Probabilities]) -> Probabilities:
    return {n: {i: np.mean([one[n][i] for one in several], axis=0) for i in sites} for n, sites in several[0].items()}


def predictions(data: dict[str, ProjectData], probs: Probabilities) -> evaluate.Predictions:
    """Candidates by probability; ties keep the candidates' order (path, line). Library-only
    sites keep the first one only, as in baselines.py."""
    out = {}
    for name, sites in probs.items():
        p = data[name]
        place = {i: k for k, i in enumerate(p.site_ids)}
        for site_id, x in sites.items():
            k = place[site_id]
            order = np.argsort(-x, kind='stable')
            ids = p.candidates[p.ptr[k]:p.ptr[k + 1]][order[:1] if p.kind[k] == 'library' else order]
            out[name, site_id] = {'ranked': [p.node_ids[i] for i in ids],
                                  'confidence': float(x[order[0]]) if len(x) else None}
    return out


# ── protocol ──────────────────────────────────────────────────────────────

def split(data: dict[str, ProjectData], fold_of: dict[str, int], k: int, rotation: int) -> dict[str, list[ProjectData]]:
    out = defaultdict(list)
    for n, s in fold_split(fold_of, rotation, k).items():
        out[s].append(data[n])
    return out


def tune(data: dict[str, ProjectData], fold_of: dict[str, int], k: int, rotation: int, layers: int, top1: Top1) -> dict:
    """The setting to use in this rotation, from its training and validation folds alone."""
    s = split(data, fold_of, k, rotation)
    tried = []
    for g in GRID:
        setting = {'layers': layers, **g}
        _, history = fit(s['train'], s['val'], setting, SEEDS[0], top1)
        won = history[best([(h['top1'], h['mrr']) for h in history])]
        tried.append({'setting': setting, 'best': won, 'history': history})
    chosen = tried[best([(t['best']['top1'], t['best']['mrr']) for t in tried])]
    return {'setting': chosen['setting'], 'tried': tried}


def verdict(everywhere: dict, outside_tests: dict) -> str:
    """The criterion fixed before the run: the 95 % interval lies above 0."""
    if everywhere['low'] > 0:
        return 'better' if outside_tests['low'] > 0 else 'better only through test fakes'
    return 'no difference shown'


def save(run: Path, method: str, sites: list[dict], preds: list[evaluate.Predictions], k: int) -> None:
    """One line per site: the test rotation's prediction, and the answer (first candidate)
    and confidence of the rotation that validated on this fold, which is another model."""
    with open(run / f'predictions-{method}.jsonl', 'w', encoding='utf-8') as f:
        for s in sites:
            key, fold = evaluate.key(s), s['fold']
            val = preds[(fold - 1) % k][key]
            f.write(json.dumps({'project': key[0], 'site_id': key[1], 'fold': fold, 'library': s['library'],
                                **preds[fold][key], 'ranked_as_val': val['ranked'][:1],
                                'confidence_as_val': val['confidence']}) + '\n')


def saved(run: Path, method: str, k: int) -> Callable[[int], evaluate.Predictions]:
    """Saved predictions for each rotation's test and validation folds. The rules of
    baselines.py answer the same in every rotation and save no ``ranked_as_val``."""
    out: list[evaluate.Predictions] = [{} for _ in range(k)]
    with open(run / f'predictions-{method}.jsonl', encoding='utf-8') as f:
        for r in map(json.loads, f):
            key = r['project'], r['site_id']
            out[r['fold']][key] = {'ranked': r['ranked'], 'confidence': r['confidence']}
            out[(r['fold'] - 1) % k][key] = {'ranked': r.get('ranked_as_val', r['ranked']),
                                             'confidence': r['confidence_as_val']}
    return out.__getitem__


def compare(sites: list[dict], a: evaluate.Predictions, b: evaluate.Predictions) -> dict:
    """Top-1 of ``a`` minus ``b`` on both groups of sites the criterion names."""
    d = {g: evaluate.paired_difference([s for s in sites if g == 'all' or g in s['groups']], a, b)
         for g in evaluate.COMPARED}
    return {**d, 'verdict': verdict(*(d[g] for g in evaluate.COMPARED))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/, repos/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    ap.add_argument('--embeddings', required=True, type=Path, help='run directory of embed.py')
    ap.add_argument('--baselines', required=True, type=Path, help='run directory of baselines.py')
    ap.add_argument('--name', default='step4-models')
    ap.add_argument('--device', default='cpu',
                    help='on mps the memory grows with every new batch shape (54 GB after half an hour)')
    args = ap.parse_args(argv)
    work, cand, emb, base = (getattr(args, x).expanduser() for x in ('work', 'candidates', 'embeddings', 'baselines'))

    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')}
    inputs |= {f'embeddings/{f}': emb / f for f in ('embeddings.npy', 'rows.json')}
    inputs |= {f'baselines/{m}': base / f'predictions-{m}.jsonl' for m in BASELINES}
    out = runs.create(work, args.name, {
        'models': MODELS, 'grid': GRID, 'seeds': SEEDS, 'config': CONFIG, 'epochs': EPOCHS, 'patience': PATIENCE,
        'sites_per_step': SITES_PER_STEP, 'sampled_candidates': CANDIDATES, 'weight_decay': WEIGHT_DECAY,
        'device': args.device, 'runs': [cand.name, emb.name, base.name],
        'versions': {p: metadata.version(p) for p in ('torch', 'torch-geometric', 'numpy')}}, inputs, SEEDS[0])

    fold_of, k = evaluate.load_folds(work)
    sites = evaluate.load_sites(work, cand)
    project_sites = [s for s in sites if not s['library']]
    data = load(work, cand, emb, args.device)

    def top1(probs: Probabilities) -> tuple[float, float]:
        r = evaluate.ranking([s for s in project_sites if s['project'] in probs], predictions(data, probs))
        return r['top1'], r['mrr']

    # 1. settings, on validation folds only
    tuning: dict = {m: [] for m in MODELS}
    for m, layers in MODELS.items():
        for f in range(k):
            tuning[m].append(tune(data, fold_of, k, f, layers, top1))
            print(m, 'rotation', f, tuning[m][-1]['setting'],
                  [f'{t["best"]["top1"]:.3f}' for t in tuning[m][-1]['tried']], flush=True)
            (out / 'tuning.json').write_text(json.dumps(tuning, indent=1) + '\n')

    # 2. final models; the test folds are predicted here, once
    preds: dict[str, list[evaluate.Predictions]] = {m: [] for m in MODELS}
    by_seed: dict[str, list[evaluate.Predictions]] = {m: [{} for _ in SEEDS] for m in MODELS}
    for m in MODELS:
        for f in range(k):
            s, several = split(data, fold_of, k, f), []
            for i, seed in enumerate(SEEDS):
                net, _ = fit(s['train'], s['val'], tuning[m][f]['setting'], seed, top1)
                torch.save(net.state_dict(), out / f'model-{m}-rotation{f}-seed{seed}.pt')
                several.append(predict(net, s['val'] + s['test']))
                by_seed[m][i] |= predictions(data, {p.name: several[-1][p.name] for p in s['test']})
            preds[m].append(predictions(data, average(several)))
            print(m, 'rotation', f, 'done', flush=True)
        save(out, m, sites, preds[m], k)

    # 3. one table
    methods = {b: saved(base, b, k) for b in BASELINES} | {m: preds[m].__getitem__ for m in MODELS}
    r = evaluate.report(sites, methods, fold_of, k, reference=REFERENCE)
    tested = {m: {evaluate.key(s): of(s['fold'])[evaluate.key(s)] for s in project_sites} for m, of in methods.items()}
    r['verdicts'] = {f'{a} - {b}': compare(project_sites, tested[a], tested[b])
                     for a, b in (('text', REFERENCE), ('gnn', REFERENCE), ('gnn', 'text'))}
    r['top1_by_seed'] = {m: {seed: evaluate.ranking(project_sites, one)['top1'] for seed, one in zip(SEEDS, by_seed[m])}
                         for m in MODELS}
    (out / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    text = evaluate.markdown(r, 'Models and rule baselines') + '\nCriterion (95 % interval over projects above 0):\n\n'
    for name, v in r['verdicts'].items():
        text += f'- {name}: **{v["verdict"]}**; ' + '; '.join(
            f'{g} {100 * v[g]["difference"]:+.1f} ({100 * v[g]["low"]:+.1f} to {100 * v[g]["high"]:+.1f})'
            for g in evaluate.COMPARED) + '\n'
    text += '\nTop-1 of the single seeds: ' + '; '.join(
        f'{m} ' + ', '.join(f'{x:.1%}' for x in v.values()) for m, v in r['top1_by_seed'].items()) + '\n'
    (out / 'report.md').write_text(text)
    print(text)
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
