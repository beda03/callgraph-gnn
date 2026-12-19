"""
Retrain the GNN of train.py with one kind of input taken away (ablations).

    python pipeline/ablate.py --work ~/dl_work/v2 --candidates <run> --embeddings <run> --baselines <run> \\
        --models <step 4 run> --name step6-ablations

Trials (``TRIALS``), fixed before the run:
  no_pycg      without what PyCG said: the candidate's source "pycg" and the
               site's four PyCG states. The candidate list still holds PyCG's
               targets, and a candidate without any source can only be one.
  graph_only   without the UniXcoder embeddings of nodes and call sites
  no_inherits  without INHERITS edges and the numbers that come from them
               (bases, subclasses, candidate in a super- or subclass)

With ``--first <that run>`` the two extra trials (``EXTRA``) run instead:
  pycg_free    no_pycg, and PyCG's targets are no candidates either: those only
               PyCG named are dropped, and a list left empty gets the arity
               rule of candidates.py
  control      nothing taken away: how much the same network differs from step
               4's only because it was trained again
An input "has an effect" if the interval of trial - full GNN excludes 0, that
difference is larger than the control's, and the interval of trial - control
excludes 0 too.

An input is taken away by setting it to 0, so the network, its first weights
and (but for pycg_free) the candidates are those of the full model. Learning
rate and dropout per rotation are the ones step 4 chose for the full GNN
(``tuning.json``); only the epoch is picked again, on the validation fold.
Nothing is chosen on a test fold. One CPU thread: with several, the same seed gives different models.

Output as in train.py; the report compares every trial with the full GNN.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import candidates
import evaluate
import runs
import torch
import train
from features import NODE_FEATURES, PAIR_FEATURES, SITE_FEATURES
from model import ProjectData

FULL = 'gnn'
EARLIER = ('pycg+name', 'text', FULL)       # compared with, from their saved predictions
PYCG_PAIR, PYCG_SITE = ('from_pycg',), tuple(SITE_FEATURES)
INHERITED_NODE, INHERITED_PAIR = ('bases', 'subclasses'), ('in_superclass', 'in_subclass')


def _zero(x, names: list[str], gone: tuple[str, ...]):
    """A copy of ``x`` with these columns set to 0."""
    x = x.clone() if isinstance(x, torch.Tensor) else x.copy()
    x[:, [names.index(n) for n in gone]] = 0
    return x


def no_pycg(p: ProjectData) -> ProjectData:
    return replace(p, pairs=_zero(p.pairs, PAIR_FEATURES, PYCG_PAIR),
                   site_features=_zero(p.site_features, SITE_FEATURES, PYCG_SITE))


def graph_only(p: ProjectData) -> ProjectData:
    return replace(p, text=torch.zeros_like(p.text), site_text=torch.zeros_like(p.site_text))


def no_inherits(p: ProjectData) -> ProjectData:
    return replace(p, edges={t: e for t, e in p.edges.items() if t != 'INHERITS'},
                   numbers=_zero(p.numbers, NODE_FEATURES, INHERITED_NODE),
                   pairs=_zero(p.pairs, PAIR_FEATURES, INHERITED_PAIR))


TRIALS: dict[str, Callable[[ProjectData], ProjectData]] = {
    'no_pycg': no_pycg, 'graph_only': graph_only, 'no_inherits': no_inherits}
EXTRA: dict[str, Callable[[ProjectData], ProjectData]] = {'pycg_free': no_pycg, 'control': lambda p: p}


def without_pycg(work: Path, candidates_run: Path, out: Path) -> None:
    """The candidates of the same sites by the same rules, had PyCG never run."""
    rows, _ = candidates.load_rows(candidates_run)
    mine: dict[str, list[str]] = {}
    for r in rows:
        mine.setdefault(r['project'], []).append(r['site_id'])
    new, arity = [], {}
    for project, ids in mine.items():
        graph = json.loads((work / 'data' / project / 'graph.json').read_text(encoding='utf-8'))
        rules = candidates.ProjectCandidates(graph)
        site_of = {s['id']: s for s in graph['call_sites']}
        found = [{'project': project, 'site_id': i, **rules.for_site(site_of[i])} for i in ids]
        keys = sorted({r['arity_key'] for r in found if r['arity_key']})
        arity[project] = {k: rules.arity_candidates(k) for k in keys}
        new += found
    candidates.save(out, new, arity)


def chosen_settings(models_run: Path, k: int) -> list[dict]:
    """Per rotation, what step 4 chose for the full GNN on its validation fold."""
    tuned = json.loads((models_run / 'tuning.json').read_text(encoding='utf-8'))[FULL]
    assert len(tuned) == k and all(t['setting']['layers'] == train.MODELS[FULL] for t in tuned)
    return [t['setting'] for t in tuned]


def verdict(d: dict) -> str:
    """Of one difference: where its 95 % interval over projects lies."""
    return 'higher' if d['low'] > 0 else 'lower' if d['high'] < 0 else 'no difference shown'


def differences(sites: list[dict], a: evaluate.Predictions, b: evaluate.Predictions) -> dict:
    """Top-1 of ``a`` minus ``b`` on all sites and on those with a target outside test code."""
    out = {}
    for g in evaluate.COMPARED:
        d = evaluate.paired_difference([s for s in sites if g == 'all' or g in s['groups']], a, b)
        out[g] = {**d, 'verdict': verdict(d)}
    return out


def effects(d: dict) -> dict:
    """The rule fixed before the results were seen, per trial and group of sites: the interval of
    trial - full GNN excludes 0, that difference is larger than the control's, and the interval of
    trial - control excludes 0."""
    noise = d[f'control - {FULL}']
    return {name.removesuffix(f' - {FULL}'): {
        g: 'no difference shown' not in (x['verdict'], d[name.replace(FULL, 'control')][g]['verdict'])
        and abs(x['difference']) > abs(noise[g]['difference'])
        for g, x in groups.items()}
        for name, groups in d.items() if name.endswith(f' - {FULL}') and not name.startswith('control')}


def markdown(r: dict) -> str:
    out = ['# Ablations of the GNN', '', f'{r["n"]} evaluation sites.', '',
           '| method | ' + ' | '.join(f'Top-1 / MRR / Recall@5, {g}' for g in evaluate.COMPARED) + ' |',
           '|---' * (len(evaluate.COMPARED) + 1) + '|']
    for m, groups in r['methods'].items():
        out.append(f'| {m} | ' + ' | '.join(
            f'{x["top1"]:.1%} / {x["mrr"]:.3f} / {x["recall@5"]:.1%}' for x in groups.values()) + ' |')
    out += ['', 'Top-1 differences, points (95 % interval over projects):', '',
            '| | sites | difference | interval | projects better / worse / equal | |', '|---' * 6 + '|']
    for name, groups in r['differences'].items():
        for g, d in groups.items():
            out.append(f'| {name} | {g} | {100 * d["difference"]:+.1f} | {100 * d["low"]:+.1f} to {100 * d["high"]:+.1f} | '
                       + ' / '.join(str(d['projects'][x]) for x in ('better', 'worse', 'equal')) + f' | {d["verdict"]} |')
    if 'effects' in r:
        out += ['', 'Effect (the intervals of trial - gnn and of trial - control exclude 0, and the '
                'difference to gnn is larger than the control\'s):', '',
                *(f'- {t}: ' + '; '.join(f'{g}: {"yes" if x else "not shown"}' for g, x in groups.items())
                  for t, groups in r['effects'].items())]
    out += ['', 'Top-1 of the single seeds: ' + '; '.join(
        f'{m} ' + ', '.join(f'{x:.1%}' for x in v.values()) for m, v in r['top1_by_seed'].items())]
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/, repos/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    ap.add_argument('--embeddings', required=True, type=Path, help='run directory of embed.py')
    ap.add_argument('--baselines', required=True, type=Path, help='run directory of baselines.py')
    ap.add_argument('--models', required=True, type=Path, help='run directory of train.py')
    ap.add_argument('--first', type=Path, help='run directory of the first trials: run the two extra ones')
    ap.add_argument('--name', default=None, help='default: step6-ablations, or step6-ablations-extra')
    args = ap.parse_args(argv)
    work, cand, emb, base, models = (getattr(args, x).expanduser()
                                     for x in ('work', 'candidates', 'embeddings', 'baselines', 'models'))
    first = args.first.expanduser() if args.first else None
    trials = EXTRA if first else TRIALS
    torch.set_num_threads(1)

    fold_of, k = evaluate.load_folds(work)
    settings = chosen_settings(models, k)
    of = {m: base if m == 'pycg+name' else models for m in EARLIER}
    if first:
        of |= {'name': base} | {t: first for t in TRIALS}
    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')}
    inputs |= {f'embeddings/{f}': emb / f for f in ('embeddings.npy', 'rows.json')}
    inputs |= {f'{m} predictions': run / f'predictions-{m}.jsonl' for m, run in of.items()}
    inputs |= {'tuning.json': models / 'tuning.json'}
    out = runs.create(work, args.name or ('step6-ablations-extra' if first else 'step6-ablations'), {
        'trials': list(trials), 'settings': settings, 'seeds': train.SEEDS, 'config': train.CONFIG,
        'epochs': train.EPOCHS, 'patience': train.PATIENCE, 'sites_per_step': train.SITES_PER_STEP,
        'sampled_candidates': train.CANDIDATES, 'weight_decay': train.WEIGHT_DECAY, 'device': 'cpu',
        'threads': torch.get_num_threads(),
        'runs': [x.name for x in (cand, emb, base, models, first) if x],
        'versions': {p: metadata.version(p) for p in ('torch', 'torch-geometric', 'numpy')}}, inputs, train.SEEDS[0])

    sites = evaluate.load_sites(work, cand)
    project_sites = [s for s in sites if not s['library']]
    full = train.load(work, cand, emb, 'cpu')

    tested: dict[str, evaluate.Predictions] = {}
    for m, run in of.items():
        saved = train.saved(run, m, k)
        tested[m] = {evaluate.key(s): saved(s['fold'])[evaluate.key(s)] for s in project_sites}
    by_seed: dict[str, list[evaluate.Predictions]] = {}
    history: dict[str, list] = {}
    for trial, change in trials.items():
        source = full
        if trial == 'pycg_free':
            without_pycg(work, cand, out / 'candidates-pycg_free')
            source = train.load(work, out / 'candidates-pycg_free', emb, 'cpu')
        data = {n: change(p) for n, p in source.items()}

        def top1(probs: train.Probabilities, data=data) -> tuple[float, float]:
            r = evaluate.ranking([s for s in project_sites if s['project'] in probs], train.predictions(data, probs))
            return r['top1'], r['mrr']
        preds: list[evaluate.Predictions] = []
        by_seed[trial], history[trial] = [{} for _ in train.SEEDS], []
        for f in range(k):
            s, several = train.split(data, fold_of, k, f), []
            for i, seed in enumerate(train.SEEDS):
                net, h = train.fit(s['train'], s['val'], settings[f], seed, top1)
                torch.save(net.state_dict(), out / f'model-{trial}-rotation{f}-seed{seed}.pt')
                several.append(train.predict(net, s['val'] + s['test']))
                by_seed[trial][i] |= train.predictions(data, {p.name: several[-1][p.name] for p in s['test']})
                history[trial].append({'rotation': f, 'seed': seed, 'history': h})
                (out / 'history.json').write_text(json.dumps(history, indent=1) + '\n')
            preds.append(train.predictions(data, train.average(several)))
            print(trial, 'rotation', f, 'done', flush=True)
        train.save(out, trial, sites, preds, k)
        tested[trial] = {evaluate.key(s): preds[s['fold']][evaluate.key(s)] for s in project_sites}

    pairs = [(t, b) for t in TRIALS for b in (FULL, 'pycg+name')] + [('graph_only', 'text')]
    if first:
        pairs = [(t, FULL) for t in (*TRIALS, *EXTRA)] + [('pycg_free', 'pycg+name'), ('pycg_free', 'name')]
        pairs += [(t, 'control') for t in (*TRIALS, 'pycg_free')]
    r = {'n': len(project_sites),
         'methods': {m: {g: evaluate.ranking([s for s in project_sites if g == 'all' or g in s['groups']], x)
                         for g in evaluate.COMPARED} for m, x in tested.items()},
         'differences': {f'{a} - {b}': differences(project_sites, tested[a], tested[b]) for a, b in pairs},
         'top1_by_seed': {t: {seed: evaluate.ranking(project_sites, one)['top1'] for seed, one in zip(train.SEEDS, x)}
                          for t, x in by_seed.items()}}
    if first:
        r['effects'] = effects(r['differences'])
    (out / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    (out / 'report.md').write_text(markdown(r))
    print(markdown(r))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
