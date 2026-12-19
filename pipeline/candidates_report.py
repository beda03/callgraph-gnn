"""
How good are the candidates? The only step-1 script that compares them with the labels.

    python pipeline/candidates_report.py --work ~/dl_work --candidates <run dir of candidates.py>

Over the evaluation sites (unresolved, non-test; each tested once in the CV).
hit = at least one right target among the candidates. A site whose right
target is not among them stays in the denominator. Writes ``report.json`` and
``report.md`` into the run directory.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import candidates
from align import is_test_path


def _sizes(sizes: list[int]) -> dict:
    s = sorted(sizes)
    return {'size_median': statistics.median(s), 'size_p90': s[int(.9 * len(s))], 'size_max': s[-1]} if s else {}


def _group(sites: list[dict]) -> dict:
    n, hit = len(sites), sum(s['hit'] for s in sites)
    return {'n': n, 'hit': hit, 'recall': hit / n if n else None,
            'label_share': sum(s['labels_found'] for s in sites) / n if n else None,
            **_sizes([len(s['cands']) for s in sites])}


def readme_numbers(sites: list[dict]) -> dict:
    """README's name-candidate columns: any language, instantiation sites left out."""
    s = [x for x in sites if not x['instantiation']]
    hit = [bool(x['labels'] & set(x['names_any_language'])) for x in s]
    return {'n': len(s), 'name_cand_recall': sum(hit) / len(s),
            'unique_right': sum(h and len(x['names_any_language']) == 1 for h, x in zip(hit, s)) / len(s),
            'no_name_cand': sum(not x['names_any_language'] for x in s) / len(s)} if s else {}


def analyse(data: Path, dataset: Path, run: Path) -> dict:
    rows, arity = candidates.load_rows(run)
    row_of = {(r['project'], r['site_id']): r for r in rows}
    with open(dataset / 'cv_examples.jsonl', encoding='utf-8') as f:
        examples = [e for e in map(json.loads, f) if e['site_class'] == 'main']

    by_project = defaultdict(list)
    for e in examples:
        by_project[e['project']].append(e)
    sites, library = [], []
    for project, es in by_project.items():
        graph = json.loads((data / project / 'graph.json').read_text(encoding='utf-8'))
        path_of = {n['id']: n.get('path') for n in graph['nodes']}
        name_of = {s['id']: s['callee_name'] for s in graph['call_sites']}
        any_language = candidates.ProjectCandidates(graph, python_only=False).by_name
        for e in es:
            r = row_of[project, e['site_id']]
            cands = r['candidates'] or {i: ['arity'] for i in arity[project][r['arity_key']]}
            labels = set(e['labels'])
            sites.append({
                'project': project, 'fold': e['fold'], 'instantiation': e['instantiation'], 'labels': labels,
                'cands': cands, 'pycg': r['pycg'], 'hit': bool(labels & set(cands)),
                'labels_found': len(labels & set(cands)) / len(labels),
                'right_sources': {s for i in labels & set(cands) for s in cands[i]},
                'names_any_language': any_language.get(name_of[e['site_id']] or '', []),
                'labels_in_tests': all(is_test_path(path_of[i]) for i in labels)})
    for project in {r['project'] for r in rows}:
        library += [row_of[project, x['site_id']] for x in candidates.library_rows(data / project)]

    def having(source):
        return [s for s in sites if any(source in src for src in s['cands'].values())]

    def without(source):
        return [s for s in sites if not any(source in src for src in s['cands'].values())]

    def ceiling(*sources):
        return sum(bool(s['right_sources'] & set(sources)) for s in sites)

    groups = {
        'all': sites,
        'without instantiation': [s for s in sites if not s['instantiation']],
        'instantiation': [s for s in sites if s['instantiation']],
        'name candidates': having('name'),
        'no name candidate': without('name'),
        'union empty': [s for s in sites if not s['cands'] or 'arity' in next(iter(s['cands'].values()))],
        'only wrong candidates': [s for s in sites if s['cands'] and not s['hit']],
        'pycg misses': [s for s in sites if 'pycg' not in s['right_sources']],
        'targets only in test code': [s for s in sites if s['labels_in_tests']],
    }
    per_project = {p: _group([s for s in sites if s['project'] == p]) for p in by_project}
    per_fold = {f: _group([s for s in sites if s['fold'] == f]) for f in sorted({s['fold'] for s in sites})}
    recalls = [g['recall'] for g in per_fold.values()]
    return {
        'readme': readme_numbers(sites),
        'groups': {k: _group(v) for k, v in groups.items()},
        'no candidate at all': sum(not s['cands'] for s in sites),
        'ceilings': {'name': ceiling('name'), 'pycg': ceiling('pycg'), 'name + class': ceiling('name', 'class'),
                     'name + pycg': ceiling('name', 'pycg'), 'name + class + pycg': ceiling('name', 'class', 'pycg'),
                     'with arity': ceiling(*candidates.SOURCES)},
        'pycg': {'n': len(sites), 'matched': sum(s['pycg'] != 'unmatched' for s in sites),
                 'answered': sum(s['pycg'] == 'project' for s in sites), 'contains': ceiling('pycg'),
                 'status': dict(Counter(s['pycg'] for s in sites))},
        'library': {'n': len(library), 'with non-arity candidates': sum(bool(r['candidates']) for r in library),
                    'pycg gives a project target': sum(r['pycg'] == 'project' for r in library),
                    **_sizes([len(r['candidates'] or arity[r['project']][r['arity_key']]) for r in library])},
        'recall by fold': {'per_fold': per_fold, 'mean': statistics.mean(recalls) if recalls else None,
                           'sd': statistics.stdev(recalls) if len(recalls) > 1 else None},
        'recall by project': {'n': len(per_project),     # projects with >= 1 evaluation site
                              'mean': statistics.mean(g['recall'] for g in per_project.values()),
                              'per_project': per_project},
    }


def markdown(r: dict) -> str:
    def pct(x):
        return '-' if x is None else f'{x:.2%}'
    n = r['groups']['all']['n']
    q, p, lib, fold = r['readme'], r['pycg'], r['library'], r['recall by fold']
    out = ['# Candidates', '', f'README check ({q["n"]} sites, name candidates of any language): '
           f'recall {pct(q["name_cand_recall"])}, unique & right {pct(q["unique_right"])}, '
           f'none {pct(q["no_name_cand"])}', '',
           '| group | sites | right target among candidates | recall | share of labels | median | p90 | max |',
           '|---|---|---|---|---|---|---|---|']
    out += [f'| {k} | {g["n"]} | {g["hit"]} | {pct(g["recall"])} | {pct(g["label_share"])} | '
            f'{g.get("size_median", "-")} | {g.get("size_p90", "-")} | {g.get("size_max", "-")} |'
            for k, g in r['groups'].items()]
    out += ['', '| sources | sites with a right target | ceiling |', '|---|---|---|']
    out += [f'| {k} | {v} | {pct(v / n)} |' for k, v in r['ceilings'].items()]
    out += ['', f'PyCG over {n} sites: matched {p["matched"]}, answers with a project function {p["answered"]} '
            f'({pct(p["answered"] / n)}), contains the target {p["contains"]} ({pct(p["contains"] / n)}); '
            f'status {p["status"]}', '',
            f'Recall by fold {pct(fold["mean"])} ± {pct(fold["sd"])}; by project '
            f'{pct(r["recall by project"]["mean"])} (n = {r["recall by project"]["n"]})',
            '', f'Library-only sites: {lib["n"]}, with name/class/PyCG candidates {lib["with non-arity candidates"]}, '
            f'PyCG gives a project target {lib["pycg gives a project target"]}']
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='batch.py work directory')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    args = ap.parse_args(argv)
    work, run = args.work.expanduser(), args.candidates.expanduser()
    r = analyse(work / 'data', work / 'dataset', run)
    (run / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    (run / 'report.md').write_text(markdown(r))
    print(markdown(r))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
