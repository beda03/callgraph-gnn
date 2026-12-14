"""
Headroom of LTB-as-is on executed call sites, per project and pooled.

    python pipeline/headroom.py data/marshmallow data/structlog data/funcy [--scope src]
    python pipeline/headroom.py --data <work>/data [--scope src] [--pooled-only]

P = executed sites whose runtime callees include >= 1 project function.
  recall   = |LTB resolved and right| / |P|        headroom = 1 - recall
  weighted = the same, weighted by runtime observation count
Unresolved sites in P are broken down by callee kind ("instantiation" = the
tracer saw a project class being instantiated), and — for the others — by how
a plain name-matching baseline (proposal baseline b) would fare:
  name-cand recall  the true callee is among project callables with that name
  unique & right    exactly one such callable, and it is right (trivial)
  no name cand      no project callable has that name (needs arity/scope cands)
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

_CALLABLE = ('FUNCTION', 'METHOD', 'CONSTRUCTOR')


def analyse(dirs: list[Path], scope: str) -> dict:
    t: Counter = Counter()
    kinds: Counter = Counter()
    cand: Counter = Counter()
    sizes: list[int] = []
    for d in dirs:
        graph = json.loads((d / 'graph.json').read_text(encoding='utf-8'))
        by_name: dict[str, list[str]] = defaultdict(list)
        for n in graph['nodes']:
            if n['type'] in _CALLABLE:
                by_name[n['name']].append(n['id'])
        with open(d / 'labels.jsonl', encoding='utf-8') as f:
            rows = [json.loads(line) for line in f]
        for r in rows:
            if r['label_kind'] != 'project' or (scope == 'src' and r['is_test_code']):
                continue
            t['P'] += 1
            t['obs'] += r['observations']
            if r['ltb_status'] == 'resolved':
                t['correct' if r['ltb_correct'] else 'wrong'] += 1
                if r['ltb_correct']:
                    t['obs_hit'] += r['observations']
                continue
            t['unresolved'] += 1
            if r.get('instantiated_classes'):
                kinds['instantiation'] += 1
                continue
            kinds[r['callee_kind']] += 1
            cands = by_name.get(r['callee_name'] or '', [])
            hit = any(c in cands for c in r['runtime_callees'])
            sizes.append(len(cands))
            cand['n'] += 1
            cand['hit'] += hit
            cand['unique_right'] += hit and len(cands) == 1
            cand['none'] += not cands
    P, n = t['P'], cand['n']
    return {
        'projects': [d.name for d in dirs], 'scope': scope,
        'P': P, 'ltb_correct': t['correct'], 'ltb_wrong': t['wrong'],
        'ltb_unresolved': t['unresolved'],
        'recall': t['correct'] / P if P else None,
        'headroom': 1 - t['correct'] / P if P else None,
        'weighted_recall': t['obs_hit'] / t['obs'] if t['obs'] else None,
        'unresolved_by_kind': dict(kinds.most_common()),
        'non_instantiation_unresolved': n,
        'name_cand_recall': cand['hit'] / n if n else None,
        'name_unique_right': cand['unique_right'] / n if n else None,
        'no_name_cand': cand['none'] / n if n else None,
        'cand_size_median': statistics.median(sizes) if sizes else None,
        'cand_size_p90': sorted(sizes)[int(.9 * len(sizes))] if sizes else None,
    }


def _pct(x):
    return '-' if x is None else f'{x:.1%}'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    ap.add_argument('dirs', nargs='*', type=Path, help='collect.py output dirs')
    ap.add_argument('--data', type=Path, help='batch.py <work>/data: every project with status ok')
    ap.add_argument('--pooled-only', action='store_true')
    ap.add_argument('--scope', choices=('all', 'src'), default='all',
                    help='src = drop call sites in test code')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    if args.data:
        from dataset import ok_projects  # same project set as the dataset
        args.dirs += [args.data / n for n in ok_projects(args.data)]
    if not args.dirs:
        ap.error('give project dirs or --data')

    results = [] if args.pooled_only else [analyse([d], args.scope) for d in args.dirs]
    if len(args.dirs) > 1:
        results.append(analyse(args.dirs, args.scope) | {'projects': ['POOLED']})
    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    head = ['project', 'P', 'recall', 'headroom', 'weighted', 'unres', 'instantiation',
            'name-cand rec', 'unique&right', 'no name cand']
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for r in results:
        print('| ' + ' | '.join([
            '+'.join(r['projects']), str(r['P']), _pct(r['recall']), _pct(r['headroom']),
            _pct(r['weighted_recall']), str(r['ltb_unresolved']),
            str(r['unresolved_by_kind'].get('instantiation', 0)),
            _pct(r['name_cand_recall']), _pct(r['name_unique_right']), _pct(r['no_name_cand']),
        ]) + ' |')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
