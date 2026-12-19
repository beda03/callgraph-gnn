"""
Edge-level comparison: LTB's call graph, PyCG's, and LTB's completed by each method.

    python pipeline/edges.py --work ~/dl_work/v2 --pycg <run> --baselines <run> --models <run> --name step5-edges

Reference: the runtime edges (caller function → function that ran) whose caller
is outside test code. A completed graph is LTB's plus the first answer of a
method at each executed, unresolved src site. Nothing is trained or tuned
here: predictions and thresholds are those of the baselines' and models' runs.

  recall     reference edges that are in the graph
  precision  of the graph's edges that can be judged, those in the reference. An
             edge can be judged if an *executed* src site gives it; a right
             target the tests never reached still counts as wrong
  ceiling    LTB plus every runtime target of those unresolved sites
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import evaluate
import pycg_run
import runs
from align import is_test_path
from train import saved

Edge = tuple[str, str]
COMPLETED_BY = ('pycg+name', 'text', 'gnn')
TARGETS = ('0.8', '0.9')            # precision targets whose thresholds are reused
UNION = 'LTB + PyCG'


@dataclass
class Graph:
    edges: set[Edge] = field(default_factory=set)
    judged: set[Edge] = field(default_factory=set)      # those an executed src site gives

    def __or__(self, other: Graph) -> Graph:
        return Graph(self.edges | other.edges, self.judged | other.judged)


class ProjectEdges:
    """One project's reference and graphs; only edges from src callers to Python functions."""

    def __init__(self, name: str, graph: dict, labels: list[dict], runtime: Iterable[Edge], test_roots: tuple[str, ...]):
        self.name = name
        self.graph = graph
        nodes = {n['id']: n for n in graph['nodes']}
        self.in_tests = {i: is_test_path(n.get('path') or '', test_roots) for i, n in nodes.items()}
        self.functions = {i for i, n in nodes.items()
                          if n['type'] in pycg_run.CALLABLE and n.get('language') == 'python'}
        self.reference = {(a, b) for a, b in runtime if not self.in_tests[a]}
        self.outside_tests = {(a, b) for a, b in self.reference if not self.in_tests[b]}

        executed = [r for r in labels if not r['is_test_code'] and r['label_kind'] in ('project', 'library')]
        self.executed = {r['site_id'] for r in executed}
        self.unresolved = {r['site_id']: r['caller'] for r in executed if r['ltb_status'] != 'resolved'}
        self.ltb = self._graph(
            ((e['source'], e['target']), e['call_site']) for e in graph['edges'] if e['type'] == 'CALLS')
        self.ceiling = self.ltb | self._graph(
            ((r['caller'], t), r['site_id']) for r in executed if r['site_id'] in self.unresolved
            for t in r['runtime_callees'])

    def _graph(self, given: Iterable[tuple[Edge, str | None]]) -> Graph:
        """From (edge, the site that gives it or None)."""
        out = Graph()
        for (a, b), site in given:
            if b in self.functions and not self.in_tests[a]:
                out.edges.add((a, b))
                if site in self.executed:
                    out.judged.add((a, b))
        return out

    def completed(self, preds: evaluate.Predictions, threshold: float | None) -> Graph:
        """``threshold`` None: the method abstains everywhere."""
        given = []
        for site, caller in self.unresolved.items():
            p = preds.get((self.name, site))
            if p and p['ranked'] and threshold is not None and p['confidence'] >= threshold:
                given.append(((caller, p['ranked'][0]), site))
        return self.ltb | self._graph(given)

    def pycg(self, doc: dict, root: str) -> Graph:
        """PyCG's whole graph, implicit calls (with, decorators, properties ...) included."""
        node_at = {(n['path'], n['line_start'], n['name']): n['id']
                   for n in self.graph['nodes'] if n['id'] in self.functions}
        file_at = {n['path']: n['id'] for n in self.graph['nodes'] if n['type'] == 'FILE'}
        site_at = {pycg_run.position(s): s for s in self.graph['call_sites']}
        prefix = root + '/' if root else ''
        path_of = {m: prefix + x['file'] for m, x in doc['modules'].items()}

        def node(name: str) -> str | None:
            d = doc['definitions'].get(name)
            if d is None or d['kind'] not in ('function', 'module'):
                return None
            path = path_of[d['module']]
            return file_at.get(path) if d['kind'] == 'module' else node_at.get(
                (path, d['lines'][0], name.rsplit('.', 1)[-1]))

        given = []
        for caller, calls in doc['calls'].items():
            for c in calls:
                path = path_of[c.get('module') or doc['definitions'][caller]['module']]
                site = site_at.get((path, c['line'], c['col'], *c['end']))
                # runtime edges name the site's caller too
                source = site['caller'] if site else node(caller)
                if source is None:
                    continue
                explicit = site['id'] if site and 'implicit' not in c else None
                given += [((source, t), explicit) for t in map(node, c['callees']) if t]
        return self._graph(given)


# ── scores ────────────────────────────────────────────────────────────────

def _share(a: int, b: int) -> float | None:
    return a / b if b else None


def _counts(p: ProjectEdges, g: Graph) -> dict[str, int]:
    added = g.judged - p.ltb.edges
    return {'reference': len(p.reference), 'hits': len(g.edges & p.reference),
            'reference_outside_tests': len(p.outside_tests), 'hits_outside_tests': len(g.edges & p.outside_tests),
            'edges': len(g.edges), 'judged': len(g.judged), 'right': len(g.judged & p.reference),
            'added_judged': len(added), 'added_right': len(added & p.reference)}


def score(projects: list[ProjectEdges], graphs: dict[str, Graph], fold_of: dict[str, int]) -> dict:
    """Pooled over all edges; recall also over folds and over projects."""
    per = {p.name: _counts(p, graphs[p.name]) for p in projects}

    def pooled(names: Iterable[str]) -> dict[str, int]:
        rows = [per[n] for n in names]
        return {k: sum(r[k] for r in rows) for k in rows[0]}
    out: dict = pooled(per)
    folds = {f: pooled(n for n in per if fold_of[n] == f) for f in sorted({fold_of[n] for n in per})}
    recalls = [r['hits'] / r['reference'] for r in folds.values()]
    return {**out, 'recall': _share(out['hits'], out['reference']),
            'recall_outside_tests': _share(out['hits_outside_tests'], out['reference_outside_tests']),
            'precision': _share(out['right'], out['judged']),
            'added_precision': _share(out['added_right'], out['added_judged']),
            'recall_fold_mean': statistics.mean(recalls),
            'recall_fold_sd': statistics.stdev(recalls) if len(recalls) > 1 else None,
            'recall_project_mean': statistics.mean(r['hits'] / r['reference'] for r in per.values() if r['reference']),
            'per_project': per}


def recall_difference(projects: list[ProjectEdges], a: dict[str, Graph], b: dict[str, Graph]) -> dict:
    """Recall of ``a`` minus ``b`` with the interval of ``evaluate.paired_difference``: the
    reference edges take the place of the sites, "in the graph" that of a right answer."""
    edges = [{'project': p.name, 'site_id': e, 'labels': {'in'}} for p in projects for e in sorted(p.reference)]

    def found(graphs: dict[str, Graph]) -> evaluate.Predictions:
        return {evaluate.key(s): {'ranked': ['in'] if s['site_id'] in graphs[s['project']].edges else []} for s in edges}
    return evaluate.paired_difference(edges, found(a), found(b))


def completions(projects: list[ProjectEdges], method: str, predictions: Callable[[int], evaluate.Predictions],
                selective: dict, fold_of: dict[str, int]) -> dict[str, dict[str, Graph]]:
    """LTB completed by one method: every site answered, then at each target's thresholds.
    A project takes both from the rotation that tests its fold."""
    out = {f'LTB + {method}, every site': {p.name: p.completed(predictions(fold_of[p.name]), -1.) for p in projects}}
    for t in TARGETS:
        threshold = {r['rotation']: r['threshold'] for r in selective[t]['rotations']}
        out[f'LTB + {method}, threshold for {float(t):.0%}'] = {
            p.name: p.completed(predictions(fold_of[p.name]), threshold[fold_of[p.name]]) for p in projects}
    return out


# ── run ───────────────────────────────────────────────────────────────────

def load(work: Path, names: Iterable[str]) -> list[ProjectEdges]:
    out = []
    for n in names:
        d = work / 'data' / n

        def rows(file: str) -> list[dict]:
            return [json.loads(x) for x in (d / file).read_text(encoding='utf-8').splitlines()]
        out.append(ProjectEdges(
            n, json.loads((d / 'graph.json').read_text(encoding='utf-8')), rows('labels.jsonl'),
            [(e['source'], e['target']) for e in rows('runtime_edges.jsonl')],
            tuple(json.loads((d / 'stats.json').read_text(encoding='utf-8')).get('test_roots', ()))))
    return out


def markdown(r: dict) -> str:
    def pct(x: float | None) -> str:
        return '-' if x is None else f'{x:.1%}'
    first = next(iter(r['graphs'].values()))
    out = ['# Call graphs against the runtime graph', '',
           f'{first["reference"]} runtime edges with a src caller; {first["reference_outside_tests"]} of them go to a '
           'function outside test code.', '',
           '| graph | recall | over folds | over projects | recall, target outside tests | precision | judged edges | '
           'precision of the added edges | added, judged | edges |', '|---' * 10 + '|']
    for name, g in r['graphs'].items():
        alone = name in ('LTB', 'PyCG')
        out.append(f'| {name} | {pct(g["recall"])} | {pct(g["recall_fold_mean"])} ± {pct(g["recall_fold_sd"])} | '
                   f'{pct(g["recall_project_mean"])} | {pct(g["recall_outside_tests"])} | {pct(g["precision"])} | '
                   f'{g["judged"]} | {"-" if alone else pct(g["added_precision"])} | '
                   f'{"-" if alone else g["added_judged"]} | {g["edges"]} |')
    out += ['', 'Recall differences, points (95 % interval over projects):', '',
            '| | difference | interval | projects better / worse / equal |', '|---|---|---|---|']
    for name, d in r['differences'].items():
        out.append(f'| {name} | {100 * d["difference"]:+.1f} | {100 * d["low"]:+.1f} to {100 * d["high"]:+.1f} | '
                   f'{" / ".join(map(str, d["projects"].values()))} |')
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/)')
    ap.add_argument('--pycg', required=True, type=Path, help='run directory of pycg_run.py')
    ap.add_argument('--baselines', required=True, type=Path, help='run directory of baselines.py')
    ap.add_argument('--models', required=True, type=Path, help='run directory of train.py')
    ap.add_argument('--name', default='step5-edges')
    args = ap.parse_args(argv)
    work, pycg, base, models = (getattr(args, x).expanduser() for x in ('work', 'pycg', 'baselines', 'models'))

    fold_of, k = evaluate.load_folds(work)
    projects = load(work, fold_of)
    with open(pycg / 'projects.jsonl', encoding='utf-8') as f:
        roots = {r['project']: r['root'] for r in map(json.loads, f)}
    ltb = {p.name: p.ltb for p in projects}
    by_pycg = {p.name: p.pycg(json.loads((pycg / f'{p.name}.json').read_text(encoding='utf-8')), roots[p.name])
               for p in projects}
    graphs = {'LTB': ltb, 'PyCG': by_pycg, UNION: {n: ltb[n] | by_pycg[n] for n in ltb}}

    chosen = json.loads((models / 'report.json').read_text(encoding='utf-8'))['methods']
    files = {m: (base if m == 'pycg+name' else models) / f'predictions-{m}.jsonl' for m in COMPLETED_BY}
    for m, file in files.items():
        graphs |= completions(projects, m, saved(file.parent, m, k), chosen[m]['selective'], fold_of)
    graphs['ceiling'] = {p.name: p.ceiling for p in projects}

    def every(m: str) -> dict[str, Graph]:
        return graphs[f'LTB + {m}, every site']
    r = {'graphs': {name: score(projects, g, fold_of) for name, g in graphs.items()},
         'differences': {
             'gnn − pycg+name': recall_difference(projects, every('gnn'), every('pycg+name')),
             'text − pycg+name': recall_difference(projects, every('text'), every('pycg+name')),
             'gnn − text': recall_difference(projects, every('gnn'), every('text')),
             f'pycg+name − ({UNION})': recall_difference(projects, every('pycg+name'), graphs[UNION])}}

    inputs = {f'{m} predictions': f for m, f in files.items()} | {'models/report.json': models / 'report.json'}
    inputs |= {f'pycg/{p.name}': p for p in sorted(pycg.glob('*.json*'))}
    inputs |= {f'data/{n}/{f}': work / 'data' / n / f for n in fold_of
               for f in ('graph.json', 'labels.jsonl', 'runtime_edges.jsonl')}
    out = runs.create(work, args.name, {'runs': [pycg.name, base.name, models.name], 'targets': TARGETS}, inputs)
    (out / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    (out / 'report.md').write_text(markdown(r))
    print(markdown(r))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
