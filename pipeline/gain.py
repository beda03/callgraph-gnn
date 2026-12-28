"""
Stage 1 of docs/devam_plani.md: is the models' gain real, and where does it come from?

    python pipeline/gain.py --work ~/dl_work/v2 --candidates <step 1 run> --embeddings <step 3 run> \\
        --models <step 4 run> --ablations <step 6 extra run> --name stage1-gain

Everything below was fixed in the plan before the run.

Methods, each on the candidates with PyCG (step 1) and without (step 6's
``candidates-pycg_free``):
  pycg+name  (d), the old rule
  strong     the strong rule of baselines.py (the yardstick)
  linear     a linear ranker, descriptive only: the step between rule and model.
             Score = w[form] . pair features (features.PAIR_FEATURES, one weight
             vector per form of the call: super, self, object, other; 48
             weights). Listwise loss as the models' (no "none" option), L2
             ``LINEAR_L2``, L-BFGS from 0. Weights from the rotation's training
             folds only (configuration B: main and test-code sites with a right
             candidate); nothing is chosen on a validation fold. Ties keep the
             order of (d).
Models without PyCG (inputs of step 6's pycg_free: no ``from_pycg``, no PyCG
states), each the mean of the probabilities of six seeds (``SEEDS``):
  pycg_free_text  no GraphSAGE layers; per rotation the learning rate and
                  dropout step 4 chose for its text model; all six seeds trained
  pycg_free       the GNN of step 6; seeds 13-15 are its saved models (their
                  predictions must equal the saved ones, or nothing is trained),
                  16-18 are trained here with the same settings
Models with PyCG are step 4's (three seeds), not trained again.
Memorisation: Top-1 at the evaluation-type (main) sites of the rotation's own
training projects, pooled over the five rotations, for every model.

Reading (docs/devam_plani.md):
  A  a model beats the strong rule if the 95 % interval of model - strong rule
     (no PyCG) lies above 0 on all sites and on the sites with a target
     outside test code
  B  the graph adds something if the interval of pycg_free - pycg_free_text
     lies above 0 in both groups and the difference is at least
     ``GRAPH_MARGIN`` in both; else "not shown"

One CPU thread: with several, the same seed gives different models.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import ablate
import baselines
import evaluate
import features
import numpy as np
import runs
import torch
import train
from dataset import CONFIGS, fold_split
from model import Ranker

SEEDS = (13, 14, 15, 16, 17, 18)
SAVED_SEEDS = (13, 14, 15)            # pycg_free: step 6's models
FORMS = ('super', 'self', 'object', 'other')
LINEAR_L2 = 1e-3
GRAPH_MARGIN = .015
RULES = ('pycg+name', 'strong')
FREE_MODELS = {'pycg_free_text': 'text', 'pycg_free': 'gnn'}     # → the step 4 model whose settings it uses


# ── the linear ranker ─────────────────────────────────────────────────────

def linear_inputs(work: Path, candidates_run: Path) -> dict:
    """Per site (main and test-code, configuration B): its pair features by form, which
    candidates are right, and the candidates' node ids. Static inputs; the labels are
    the runtime targets, read for the loss and the metric only."""
    with open(work / 'dataset' / 'cv_examples.jsonl', encoding='utf-8') as f:
        examples = {(e['project'], e['site_id']): e for e in map(json.loads, f)}
    out = {}
    for p in features.projects(work, candidates_run):
        for s in p.sites:
            e = examples.get((p.name, s.site_id))
            if e is None or e['site_class'] not in CONFIGS[train.CONFIG]:
                continue
            form = baselines.call_form(e)
            x = np.zeros((len(s.candidates), len(FORMS), s.pairs.shape[1]), dtype=np.float32)
            x[:, FORMS.index(form)] = s.pairs
            ids = [p.graph.ids[i] for i in s.candidates]
            out[p.name, s.site_id] = {'x': x.reshape(len(ids), -1), 'right': np.isin(ids, e['labels']),
                                      'ids': ids, 'class': e['site_class']}
    return out


def _log_sum(values: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """model._log_sum in the values' own precision (there: float32 only)."""
    top = torch.full((n,), -torch.inf, dtype=values.dtype).scatter_reduce(0, owner, values.detach(), 'amax')
    return torch.zeros(n, dtype=values.dtype).index_add(0, owner, (values - top[owner]).exp()).log() + top


def fit_linear(sites: list[dict]) -> np.ndarray:
    """Weights of the listwise loss + L2, sites with no right candidate left out."""
    sites = [s for s in sites if s['right'].any()]
    x = torch.as_tensor(np.concatenate([s['x'] for s in sites]), dtype=torch.float64)
    right = torch.as_tensor(np.concatenate([s['right'] for s in sites]))
    owner = torch.as_tensor(np.repeat(np.arange(len(sites)), [len(s['ids']) for s in sites]))
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=20, line_search_fn='strong_wolfe')

    def loss():
        opt.zero_grad()
        v = x @ w
        n = len(sites)
        value = (_log_sum(v, owner, n) - _log_sum(v[right], owner[right], n)).mean() + LINEAR_L2 * (w ** 2).sum()
        value.backward()
        return value
    opt.step(loss)
    return w.detach().numpy()


def rank_linear(w: np.ndarray, site: dict, order: list[str]) -> list[str]:
    """Candidates by score; ties in ``order`` (that of (d))."""
    score = dict(zip(site['ids'], site['x'].astype(np.float64) @ w))
    place = {i: k for k, i in enumerate(order)}
    return sorted(site['ids'], key=lambda i: (-score[i], place[i]))


def linear_predictions(inputs: dict, d: evaluate.Predictions, fold_of: dict[str, int], k: int):
    """Test predictions (rotation f predicts fold f), and the weights of each rotation."""
    preds, weights = {}, []
    for f in range(k):
        split = fold_split(fold_of, f, k)
        w = fit_linear([s for (p, _), s in inputs.items() if split[p] == 'train'])
        weights.append(w.tolist())
        preds |= {key: {'ranked': rank_linear(w, s, d[key]['ranked']), 'confidence': None}
                  for key, s in inputs.items() if split[key[0]] == 'test' and s['class'] == 'main'}
    return preds, weights


# ── the models ────────────────────────────────────────────────────────────

def saved_model(run: Path, trial: str, f: int, seed: int, setting: dict, data: dict) -> Ranker:
    first = next(iter(data.values()))
    net = Ranker(first.text.shape[1], first.numbers.shape[1], setting['layers'], setting['dropout'])
    net.load_state_dict(torch.load(run / f'model-{trial}-rotation{f}-seed{seed}.pt'))
    return net


def same_as_saved(mine: evaluate.Predictions, saved: evaluate.Predictions, keys) -> list:
    """Keys whose first answer or confidence differ (the saved validation side keeps only the first)."""
    return [key for key in keys if mine[key]['ranked'][:1] != saved[key]['ranked'][:1]
            or mine[key]['confidence'] != saved[key]['confidence']]


def memorised(data: dict, probs: train.Probabilities) -> tuple[int, int]:
    """(right first answers, sites) at the main sites of these projects."""
    right = n = 0
    for name, sites in probs.items():
        p = data[name]
        place = {i: k for k, i in enumerate(p.site_ids)}
        for site_id, x in sites.items():
            k = place[site_id]
            if p.kind[k] == 'main' and len(x):
                right += bool(p.right[p.ptr[k] + int(np.argmax(x))])     # argmax: the first of ties, as predictions()
                n += 1
    return right, n


def several_seeds(data, s, setting, seeds, top1, out, trial, saved_run=None):
    """Per seed the probabilities at the training, validation and test projects."""
    probs = []
    for seed in seeds:
        if saved_run is not None:
            net = saved_model(saved_run, trial, s['f'], seed, setting, data)
        else:
            net, _ = train.fit(s['train'], s['val'], setting, seed, top1)
            torch.save(net.state_dict(), out / f'model-{trial}-rotation{s["f"]}-seed{seed}.pt')
        probs.append(train.predict(net, s['train'] + s['val'] + s['test'], library=True))
    return probs


# ── reading ───────────────────────────────────────────────────────────────

def beats(d: dict) -> bool:
    """Question A for one difference (``ablate.differences``)."""
    return all(d[g]['low'] > 0 for g in evaluate.COMPARED)


def graph_adds(d: dict) -> bool:
    """Question B for pycg_free - pycg_free_text."""
    return all(d[g]['low'] > 0 and d[g]['difference'] >= GRAPH_MARGIN for g in evaluate.COMPARED)


def outcome(text_beats: bool, gnn_beats: bool) -> str:
    """The row of the plan's table for question A."""
    if gnn_beats:
        return 'the GNN beats the strong rule' + (' (the text model too)' if text_beats else '')
    if text_beats:
        return 'only the text model beats the strong rule: a gain beyond the rules, the graph not needed'
    return 'neither beats the strong rule: the learned gain reduces to a few rules'


def markdown(r: dict) -> str:
    g0, g1 = evaluate.COMPARED
    out = ['# Stage 1: is the gain real, where does it come from?', '',
           f'{r["n"]} evaluation sites; {r["n_outside"]} with a target outside test code.', '',
           '| method | no PyCG, all | no PyCG, outside tests | PyCG, all | PyCG, outside tests | '
           'own training projects, no PyCG | own training projects, PyCG |', '|---' * 7 + '|']
    for m, row in r['table'].items():
        cells = [f'{row[c][g]:.1%}' if row.get(c) else '' for c in ('free', 'pycg') for g in (g0, g1)]
        cells += [f'{row["memorised"][c]:.1%}' if c in row.get('memorised', {}) else '' for c in ('free', 'pycg')]
        out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    out += ['', 'Top-1 differences, points (95 % interval over projects):', '',
            '| | sites | difference | interval | projects better / worse / equal |', '|---' * 5 + '|']
    for name, groups in r['differences'].items():
        for g, d in groups.items():
            out.append(f'| {name} | {g} | {100 * d["difference"]:+.1f} | {100 * d["low"]:+.1f} to '
                       f'{100 * d["high"]:+.1f} | ' + ' / '.join(str(d['projects'][x]) for x in ('better', 'worse', 'equal')) + ' |')
    a, b = r['reading']['A'], r['reading']['B']
    out += ['', f'**A.** pycg_free_text beats the strong rule: {"yes" if a["pycg_free_text"] else "no"}; '
            f'pycg_free: {"yes" if a["pycg_free"] else "no"}. Row: {a["outcome"]}.',
            f'**B.** the graph adds something: {"yes" if b else "not shown"} '
            f'(interval above 0 and at least {100 * GRAPH_MARGIN:.1f} points in both groups).', '',
            'Top-1 of the single seeds: ' + '; '.join(
                f'{m} ' + ', '.join(f'{s}: {x:.1%}' for s, x in v.items()) for m, v in r['top1_by_seed'].items())]
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/, repos/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py (with PyCG)')
    ap.add_argument('--embeddings', required=True, type=Path, help='run directory of embed.py')
    ap.add_argument('--models', required=True, type=Path, help='run directory of train.py (step 4)')
    ap.add_argument('--ablations', required=True, type=Path, help='run directory of ablate.py --first (pycg_free)')
    ap.add_argument('--name', default='stage1-gain')
    ap.add_argument('--trial-run', action='store_true',
                    help='a test of the code only: one epoch, one new seed per model, no report printed')
    args = ap.parse_args(argv)
    work, cand, emb, models, abl = (getattr(args, x).expanduser()
                                    for x in ('work', 'candidates', 'embeddings', 'models', 'ablations'))
    free_cand = abl / 'candidates-pycg_free'
    torch.set_num_threads(1)
    seeds = {'pycg_free_text': SEEDS, 'pycg_free': SEEDS[len(SAVED_SEEDS):]}
    if args.trial_run:
        train.EPOCHS = 1
        seeds = {'pycg_free_text': SEEDS[:1], 'pycg_free': SEEDS[len(SAVED_SEEDS):][:1]}

    fold_of, k = evaluate.load_folds(work)
    tuned = json.loads((models / 'tuning.json').read_text(encoding='utf-8'))
    settings = {t: [x['setting'] for x in tuned[m]] for t, m in FREE_MODELS.items()}
    assert settings['pycg_free'] == ablate.chosen_settings(models, k)
    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')}
    inputs |= {f'candidates-pycg_free/{f}': free_cand / f for f in ('candidates.jsonl', 'arity.json')}
    inputs |= {f'embeddings/{f}': emb / f for f in ('embeddings.npy', 'rows.json')}
    inputs |= {f'{m} predictions': models / f'predictions-{m}.jsonl' for m in train.MODELS}
    inputs |= {'pycg_free predictions': abl / 'predictions-pycg_free.jsonl', 'tuning.json': models / 'tuning.json'}
    inputs |= {f'pycg_free model {f} {s}': abl / f'model-pycg_free-rotation{f}-seed{s}.pt'
               for f in range(k) for s in SAVED_SEEDS}
    out = runs.create(work, args.name, {
        'seeds': seeds, 'saved_seeds': SAVED_SEEDS, 'settings': settings, 'config': train.CONFIG,
        'epochs': train.EPOCHS, 'patience': train.PATIENCE, 'sites_per_step': train.SITES_PER_STEP,
        'sampled_candidates': train.CANDIDATES, 'weight_decay': train.WEIGHT_DECAY, 'linear_l2': LINEAR_L2,
        'forms': FORMS, 'graph_margin': GRAPH_MARGIN, 'device': 'cpu', 'threads': torch.get_num_threads(),
        'trial_run': args.trial_run, 'runs': [x.name for x in (cand, emb, models, abl)],
        'versions': {p: metadata.version(p) for p in ('torch', 'torch-geometric', 'numpy')}}, inputs, SEEDS[0])

    # 1. rules and the linear ranker, with and without PyCG
    sites = {c: evaluate.load_sites(work, run) for c, run in (('pycg', cand), ('free', free_cand))}
    project_sites = [s for s in sites['pycg'] if not s['library']]
    tested: dict[str, dict[str, evaluate.Predictions]] = defaultdict(dict)     # setting → method → predictions
    weights = {}
    for c, run in (('pycg', cand), ('free', free_cand)):
        answers = baselines.all_answers(work, run, sites[c])
        for m in RULES:
            preds = baselines.rotation_predictions(sites[c], answers[m], fold_of, k)
            tested[c][m] = {evaluate.key(s): preds[s['fold']][evaluate.key(s)] for s in project_sites}
            train.save(out, f'{m}-{c}', sites[c], preds, k)
        tested[c]['linear'], weights[c] = linear_predictions(linear_inputs(work, run), tested[c]['pycg+name'], fold_of, k)
        print('rules and linear ranker done:', c, flush=True)
    (out / 'linear-weights.json').write_text(json.dumps({'forms': FORMS, 'pairs': features.PAIR_FEATURES,
                                                         'weights': weights}) + '\n')

    # 2. models without PyCG
    data = {n: ablate.no_pycg(p) for n, p in train.load(work, free_cand, emb, 'cpu').items()}

    def top1(probs: train.Probabilities, data=data) -> tuple[float, float]:
        r = evaluate.ranking([s for s in project_sites if s['project'] in probs], train.predictions(data, probs))
        return r['top1'], r['mrr']
    saved_free = train.saved(abl, 'pycg_free', k)
    mem: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_seed: dict[str, dict[int, evaluate.Predictions]] = defaultdict(lambda: defaultdict(dict))
    free_preds: dict[str, list[evaluate.Predictions]] = {t: [] for t in FREE_MODELS}
    old, mismatch = [], []                      # before any training: do the saved seeds give the saved predictions?
    for f in range(k):
        s = {**train.split(data, fold_of, k, f), 'f': f}
        old.append(several_seeds(data, s, settings['pycg_free'][f], SAVED_SEEDS, top1, out, 'pycg_free', saved_run=abl))
        mine = train.predictions(data, train.average([{p.name: x[p.name] for p in s['val'] + s['test']} for x in old[f]]))
        mismatch += same_as_saved(mine, saved_free(f), list(mine))
    (out / 'saved-seeds-check.json').write_text(json.dumps({'differing_sites': len(mismatch)}) + '\n')
    if mismatch:
        raise SystemExit(f'pycg_free seeds 13-15 do not give the saved predictions at {len(mismatch)} sites')
    print('pycg_free seeds 13-15: the saved predictions, every site', flush=True)
    for f in range(k):
        s = {**train.split(data, fold_of, k, f), 'f': f}
        for trial in FREE_MODELS:
            probs = several_seeds(data, s, settings[trial][f], seeds[trial], top1, out, trial)
            used = list(seeds[trial])
            if trial == 'pycg_free':
                probs, used = old[f] + probs, [*SAVED_SEEDS, *used]
            avg = train.average(probs)
            free_preds[trial].append(train.predictions(data, {p.name: avg[p.name] for p in s['val'] + s['test']}))
            r, n = memorised(data, {p.name: avg[p.name] for p in s['train']})
            mem[trial][0] += r
            mem[trial][1] += n
            for seed, x in zip(used, probs):
                by_seed[trial][seed] |= train.predictions(data, {p.name: x[p.name] for p in s['test']})
            print(trial, 'rotation', f, 'done', flush=True)
    for trial in FREE_MODELS:
        train.save(out, trial, sites['free'], free_preds[trial], k)
        tested['free'][trial] = {evaluate.key(s): free_preds[trial][s['fold']][evaluate.key(s)] for s in project_sites}

    # 3. models with PyCG (step 4's, three seeds): their test predictions and memorisation
    del data, old
    full = train.load(work, cand, emb, 'cpu')
    for m in train.MODELS:
        saved = train.saved(models, m, k)
        tested['pycg'][m] = {evaluate.key(s): saved(s['fold'])[evaluate.key(s)] for s in project_sites}
        for f in range(k):
            s = train.split(full, fold_of, k, f)
            setting = tuned[m][f]['setting']
            probs = [train.predict(saved_model(models, m, f, seed, setting, full), s['train'], library=False)
                     for seed in train.SEEDS]
            r, n = memorised(full, train.average(probs))
            mem[m][0] += r
            mem[m][1] += n
        print(m, 'memorisation done', flush=True)

    # 4. report
    outside = [s for s in project_sites if 'a target outside test code' in s['groups']]

    def top1_of(preds):
        return {g: evaluate.ranking(x, preds)['top1'] for g, x in zip(evaluate.COMPARED, (project_sites, outside))}
    names = {'pycg+name': '(d), old rule', 'linear': 'linear ranker', 'strong': 'strong rule',
             'pycg_free_text': 'text model', 'text': 'text model', 'pycg_free': 'GNN', 'gnn': 'GNN'}
    table: dict[str, dict] = defaultdict(dict)
    for c, methods in tested.items():
        for m, preds in methods.items():
            row = table[names[m]]
            row[c] = top1_of(preds)
            if m in mem:
                row.setdefault('memorised', {})[c] = mem[m][0] / mem[m][1]
    free, full_ = tested['free'], tested['pycg']
    pairs = {'pycg_free_text - strong (no PyCG)': (free['pycg_free_text'], free['strong']),
             'pycg_free - strong (no PyCG)': (free['pycg_free'], free['strong']),
             'pycg_free - pycg_free_text (no PyCG)': (free['pycg_free'], free['pycg_free_text']),
             'pycg_free_text - (d) (no PyCG)': (free['pycg_free_text'], free['pycg+name']),
             'pycg_free - (d) (no PyCG)': (free['pycg_free'], free['pycg+name']),
             'linear - strong (no PyCG)': (free['linear'], free['strong']),
             'strong - (d) (no PyCG)': (free['strong'], free['pycg+name']),
             'text - strong (PyCG)': (full_['text'], full_['strong']),
             'gnn - strong (PyCG)': (full_['gnn'], full_['strong']),
             'strong - (d) (PyCG)': (full_['strong'], full_['pycg+name'])}
    diffs = {name: ablate.differences(project_sites, a, b) for name, (a, b) in pairs.items()}
    a_text = beats(diffs['pycg_free_text - strong (no PyCG)'])
    a_gnn = beats(diffs['pycg_free - strong (no PyCG)'])
    r = {'n': len(project_sites), 'n_outside': len(outside), 'table': table, 'differences': diffs,
         'reading': {'A': {'pycg_free_text': a_text, 'pycg_free': a_gnn, 'outcome': outcome(a_text, a_gnn)},
                     'B': graph_adds(diffs['pycg_free - pycg_free_text (no PyCG)'])},
         'top1_by_seed': {t: {seed: evaluate.ranking(project_sites, x)['top1'] for seed, x in v.items()}
                          for t, v in by_seed.items()},
         'memorised_sites': dict(mem)}
    (out / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    (out / 'report.md').write_text(markdown(r))
    if not args.trial_run:
        print(markdown(r))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
