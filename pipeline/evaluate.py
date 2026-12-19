"""
Evaluation shared by the rule baselines and the models.

Sites: every evaluation site (unresolved, non-test; ``labels`` = its runtime
targets) and, beside them, the executed unresolved non-test sites that reached
only library code (``library``; no right answer exists). A prediction is
``{'ranked': [node ids, best first], 'confidence': float | None}``; an empty
ranking is an abstention.

Ranking metrics, over the evaluation sites only, with every site in the
denominator (an abstention or a missing target counts as a miss):
  top1      the first candidate is a right target
  mrr       1 / rank of the first right target
  recall@5  a right target is among the first five
  labels@5  share of the site's right targets among the first five

Precision and coverage, over both kinds of site (in use nobody knows which is
which): the answer is the first candidate, given if its confidence reaches the
threshold; any answer at a library site is wrong. Each rotation picks its
threshold on its validation fold and applies it to its test fold.
  resolved  right answers / evaluation sites

Is one method better than another? ``paired_difference``: Top-1 on the same
sites, with an interval from resampling whole projects. The sd over folds says
how much the folds differ, not how sure the difference is.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import candidates
from align import is_test_path
from dataset import fold_split, select

GROUPS = ('without instantiation', 'instantiation', '>= 2 candidates', 'no name candidate',
          'pycg misses', 'a target outside test code', 'targets only in test code', 'several targets')
COMPARED = ('all', 'a target outside test code')     # a gain on test fakes alone shows in the first only
METRICS = ('top1', 'mrr', 'recall@5', 'labels@5')
Predictions = dict[tuple[str, str], dict]


def key(site: dict) -> tuple[str, str]:
    return site['project'], site['site_id']


# ── sites ─────────────────────────────────────────────────────────────────

def load_folds(work: Path) -> tuple[dict[str, int], int]:
    meta = json.loads((work / 'dataset' / 'cv_folds.json').read_text(encoding='utf-8'))
    return {n: p['fold'] for n, p in meta['projects'].items()}, meta['k']


def load_sites(work: Path, candidates_run: Path) -> list[dict]:
    meta = json.loads((work / 'dataset' / 'cv_folds.json').read_text(encoding='utf-8'))
    with open(work / 'dataset' / 'cv_examples.jsonl', encoding='utf-8') as f:
        examples = [json.loads(line) for line in f]
    tested = [e for f in range(meta['k']) for e in select(examples, meta, f)['test']]
    rows, arity = candidates.load_rows(candidates_run)
    row_of = {key(r): r for r in rows}

    sites = []
    in_tests: dict[tuple[str, str], bool] = {}
    for project in meta['projects']:
        d = work / 'data' / project
        roots = tuple(json.loads((d / 'stats.json').read_text(encoding='utf-8')).get('test_roots', ()))
        for n in json.loads((d / 'graph.json').read_text(encoding='utf-8'))['nodes']:
            in_tests[project, n['id']] = is_test_path(n.get('path') or '', roots)
    for e in tested:
        r = row_of[key(e)]
        cands = r['candidates'] or {i: ['arity'] for i in arity[e['project']][r['arity_key']]}
        labels = set(e['labels'])
        only_in_tests = all(in_tests[e['project'], i] for i in labels)
        flags = {
            'without instantiation': not e['instantiation'],
            'instantiation': e['instantiation'],
            '>= 2 candidates': len(cands) >= 2,
            'no name candidate': not any('name' in s for s in cands.values()),
            'pycg misses': not any('pycg' in cands.get(i, ()) for i in labels),
            'a target outside test code': not only_in_tests,
            'targets only in test code': only_in_tests,
            'several targets': len(labels) > 1,
        }
        sites.append({'project': e['project'], 'site_id': e['site_id'], 'path': e['path'], 'fold': e['fold'],
                      'library': False, 'labels': labels, 'groups': {g for g, v in flags.items() if v}})
    for project, p in meta['projects'].items():
        sites += [{'project': project, 'site_id': r['site_id'], 'path': r['path'], 'fold': p['fold'],
                   'library': True, 'labels': set(), 'groups': set()}
                  for r in candidates.library_rows(work / 'data' / project)]
    return sites


# ── ranking ───────────────────────────────────────────────────────────────

def _site_scores(site: dict, pred: dict) -> tuple[float, float, float, float]:
    ranked, labels = pred['ranked'], site['labels']
    rank = next((i for i, c in enumerate(ranked, 1) if c in labels), None)
    return (float(rank == 1), 1 / rank if rank else 0.0, float(rank is not None and rank <= 5),
            len(labels & set(ranked[:5])) / len(labels))


def ranking(sites: list[dict], preds: Predictions) -> dict:
    scores = [_site_scores(s, preds[key(s)]) for s in sites]
    n = len(scores)
    return {'n': n, **{m: sum(x[i] for x in scores) / n if n else None for i, m in enumerate(METRICS)}}


def summary(sites: list[dict], preds: Predictions) -> dict:
    """Over all sites, plus mean ± sd over folds and the mean over projects."""
    out = ranking(sites, preds)
    folds, projects = defaultdict(list), defaultdict(list)
    for s in sites:
        folds[s['fold']].append(s)
        projects[s['project']].append(s)
    per_fold = {f: ranking(x, preds) for f, x in sorted(folds.items())}
    per_project = {p: ranking(x, preds) for p, x in sorted(projects.items())}
    for m in METRICS:
        v = [r[m] for r in per_fold.values()]
        out[f'{m}_fold_mean'] = statistics.mean(v)
        out[f'{m}_fold_sd'] = statistics.stdev(v) if len(v) > 1 else None
        out[f'{m}_per_fold'] = {f: r[m] for f, r in per_fold.items()}
        out[f'{m}_project_mean'] = statistics.mean(r[m] for r in per_project.values())
    out['top1_per_project'] = {p: (r['n'], r['top1']) for p, r in per_project.items()}
    return out


def paired_difference(sites: list[dict], a: Predictions, b: Predictions,
                      resamples: int = 10_000, seed: int = 13) -> dict:
    """Top-1 of ``a`` minus ``b`` on the same sites, with a 95 % percentile
    interval over resampled projects (sites of one project are not independent)."""
    gain: dict[str, list[int]] = defaultdict(lambda: [0, 0])      # project → [a's extra right answers, sites]
    for s in sites:
        g = gain[s['project']]
        g[0] += _is_right(s, a[key(s)]) - _is_right(s, b[key(s)])
        g[1] += 1
    projects = [gain[p] for p in sorted(gain)]

    def share(drawn):
        return sum(g for g, _ in drawn) / sum(n for _, n in drawn)
    rng = random.Random(seed)
    drawn = sorted(share(rng.choices(projects, k=len(projects))) for _ in range(resamples))
    cut = int(.025 * resamples)
    return {'n': len(sites), 'difference': share(projects), 'low': drawn[cut], 'high': drawn[-1 - cut],
            'projects': {'better': sum(g > 0 for g, _ in projects), 'worse': sum(g < 0 for g, _ in projects),
                         'equal': sum(g == 0 for g, _ in projects)}}


# ── precision and coverage ────────────────────────────────────────────────

def _is_right(site: dict, pred: dict) -> bool:
    return bool(pred['ranked']) and pred['ranked'][0] in site['labels']


def at_threshold(sites: list[dict], preds: Predictions, threshold: float | None) -> dict:
    """``threshold`` None: abstain everywhere."""
    answered = [s for s in sites if threshold is not None and preds[key(s)]['ranked']
                and preds[key(s)]['confidence'] >= threshold]
    correct = sum(_is_right(s, preds[key(s)]) for s in answered)
    total = sum(not s['library'] for s in sites)
    return {'answered': len(answered), 'correct': correct,
            'precision': correct / len(answered) if answered else None,
            'project_sites': sum(not s['library'] for s in answered),
            'resolved': correct / total if total else None}


def curve(sites: list[dict], preds: Predictions) -> list[tuple[float, int, int]]:
    """(threshold, answered, correct) at every distinct confidence, high to low."""
    by_confidence: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for s in sites:
        p = preds[key(s)]
        if p['ranked']:
            by_confidence[p['confidence']][0] += 1
            by_confidence[p['confidence']][1] += _is_right(s, p)
    out, answered, correct = [], 0, 0
    for c in sorted(by_confidence, reverse=True):
        answered += by_confidence[c][0]
        correct += by_confidence[c][1]
        out.append((c, answered, correct))
    return out


def pick_threshold(sites: list[dict], preds: Predictions, precision: float) -> float | None:
    """The lowest threshold (most answers) whose precision is high enough."""
    good = [t for t, answered, correct in curve(sites, preds) if correct / answered >= precision]
    return min(good) if good else None


def selective(sites: list[dict], predictions: Callable[[int], Predictions], fold_of: dict[str, int],
              k: int, precision: float) -> dict:
    """``predictions(f)`` are rotation f's, for its validation and test folds."""
    rotations = []
    for f in range(k):
        split = fold_split(fold_of, f, k)
        preds = predictions(f)
        val = [s for s in sites if split[s['project']] == 'val']
        test = [s for s in sites if split[s['project']] == 'test']
        t = pick_threshold(val, preds, precision)
        rotations.append({'rotation': f, 'threshold': t,
                          'val_precision': at_threshold(val, preds, t)['precision'], **at_threshold(test, preds, t)})
    answered, correct = (sum(r[x] for r in rotations) for x in ('answered', 'correct'))
    resolved = [r['resolved'] for r in rotations if r['resolved'] is not None]
    return {'target': precision, 'answered': answered, 'correct': correct,
            'precision': correct / answered if answered else None,
            'project_sites': sum(r['project_sites'] for r in rotations),
            'resolved': correct / sum(not s['library'] for s in sites),
            'resolved_fold_mean': statistics.mean(resolved),
            'resolved_fold_sd': statistics.stdev(resolved) if len(resolved) > 1 else None,
            'rotations': rotations}


# ── one report for any set of methods ─────────────────────────────────────

def report(sites: list[dict], methods: dict[str, Callable[[int], Predictions]], fold_of: dict[str, int],
           k: int, targets: tuple[float, ...] = (.9, .8, .95), reference: str | None = None) -> dict:
    """``reference``: the method every other one is compared with (``paired_difference``)."""
    project = [s for s in sites if not s['library']]
    out: dict = {'sites': len(project), 'library_sites': len(sites) - len(project),
                 'per_fold': [sum(s['fold'] == f for s in project) for f in range(k)], 'methods': {},
                 'reference': reference}
    tested_by = {name: {key(s): predictions(s['fold'])[key(s)] for s in sites}
                 for name, predictions in methods.items()}
    for name, predictions in methods.items():
        tested = tested_by[name]
        out['methods'][name] = {
            'all': summary(project, tested),
            'groups': {g: ranking([s for s in project if g in s['groups']], tested) for g in GROUPS},
            'selective': {str(t): selective(sites, predictions, fold_of, k, t) for t in targets},
            'curve': curve(sites, tested),
        }
        if reference not in (None, name):
            out['methods'][name]['versus'] = {
                g: paired_difference(x, tested, tested_by[reference]) for g in COMPARED
                if (x := [s for s in project if g == 'all' or g in s['groups']])}
    return out


def _pct(x: float | None) -> str:
    return '-' if x is None else f'{x:.1%}'


def markdown(r: dict, title: str) -> str:
    out = [f'# {title}', '', f'{r["sites"]} evaluation sites (per test fold: '
           f'{" / ".join(map(str, r["per_fold"]))}), {r["library_sites"]} library-only sites.', '',
           '| method | Top-1 | MRR | Recall@5 | labels@5 | Top-1 over folds | Top-1 over projects |',
           '|---|---|---|---|---|---|---|']
    for name, m in r['methods'].items():
        a = m['all']
        out.append(f'| {name} | {_pct(a["top1"])} | {a["mrr"]:.3f} | {_pct(a["recall@5"])} | {_pct(a["labels@5"])} | '
                   f'{_pct(a["top1_fold_mean"])} ± {_pct(a["top1_fold_sd"])} | {_pct(a["top1_project_mean"])} |')
    out += ['', 'Top-1 / MRR / Recall@5 by group:', '',
            '| group | sites | ' + ' | '.join(r['methods']) + ' |', '|---' * (len(r['methods']) + 2) + '|']
    for g in GROUPS:
        cells = [m['groups'][g] for m in r['methods'].values()]
        out.append(f'| {g} | {cells[0]["n"]} | ' + ' | '.join(
            f'{_pct(c["top1"])} / {c["mrr"]:.3f} / {_pct(c["recall@5"])}' if c['n'] else '-' for c in cells) + ' |')
    out += ['', 'Precision and coverage, library-only sites counted (threshold from the validation fold):', '',
            '| target | method | precision on test | resolved | over folds | answers | of them at project sites |',
            '|---|---|---|---|---|---|---|']
    for t in next(iter(r['methods'].values()))['selective']:
        for name, m in r['methods'].items():
            s = m['selective'][t]
            out.append(f'| {float(t):.0%} | {name} | {_pct(s["precision"])} | {_pct(s["resolved"])} | '
                       f'{_pct(s["resolved_fold_mean"])} ± {_pct(s["resolved_fold_sd"])} | '
                       f'{s["answered"]} | {s["project_sites"]} |')
    if r['reference']:
        for g in COMPARED:
            out += ['', f'Top-1 minus {r["reference"]}, points, sites: {g} (95 % interval over projects):', '',
                    '| method | sites | difference | interval | projects better / worse / equal |', '|---|---|---|---|---|']
            for name, m in r['methods'].items():
                if g in m.get('versus', {}):
                    d = m['versus'][g]
                    out.append(f'| {name} | {d["n"]} | {100 * d["difference"]:+.1f} | {100 * d["low"]:+.1f} to '
                               f'{100 * d["high"]:+.1f} | {" / ".join(map(str, d["projects"].values()))} |')
    return '\n'.join(out) + '\n'
