"""
The rule baselines, evaluated with evaluate.py.

    python pipeline/baselines.py --work ~/dl_work/v2 --candidates <run dir of candidates.py> --name step2-baselines

  ltb        (a) LTB as is: abstains at every unresolved site
  name       (b) functions with the called name, nearest by import first
  pycg       (c) PyCG's targets in the same order; abstains if it has none
  pycg+name  (d) PyCG's targets, then the other name / class candidates, then
                 arity candidates; the same candidates the models rank
  strong     the same candidates, sorted by the information the models also
             get (``StrongRule``; fixed 21.12.2026 in docs/devam_plani.md,
             written after the results of (d) and the models were known)

Order inside each group (``Proximity``), from the graph's IMPORTS edges:
same file < imported by name (it or its class) < its file is imported < 2, 3,
... files away < not reachable; ties by directory distance, then path, line.

The strong rule sorts by these keys, the first that differs decides:
  1. PyCG named the candidate (only where PyCG is in the candidates)
  2. not an arity candidate
  3. by the form of the call: ``super().m()``: in a superclass of the caller's
     class first; ``self.m()`` / ``cls.m()``: the caller's own class, then a
     superclass, then a subclass, then the rest
  4. the candidate accepts the call's arguments
  5. a call on another object (``x.m()``, ``self.x.m()``): not in the
     caller's own class first
  6. the order of (d) (``Proximity``)
Class relations as in features.py: classes by line range, superclasses and
subclasses through INHERITS. The form of the call from ``callee_kind`` and
``callee_obj`` of the graph's ``call_sites[]``. All static.

Nothing here is tuned. Confidence of an answer = how often answers of its kind
(source, number of candidates in the group, import level, and for (d) and
the strong rule whether PyCG names a non-project target) were right on the rotation's *training*
projects, library-only sites included.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import candidates
import evaluate
import runs
from dataset import fold_split
from pycg_run import CALLABLE

METHODS = ('ltb', 'name', 'pycg', 'pycg+name', 'strong')
REFERENCE = 'pycg+name'          # (d): sees the same candidates as the models
STRONG = 'strong'
UNREACHABLE = 10 ** 6


class Proximity:
    """How near a function is to a file, through the imports of one project."""

    def __init__(self, graph: dict):
        nodes = {n['id']: n for n in graph['nodes']}
        self.functions = {i: n for i, n in nodes.items() if n['type'] in CALLABLE}
        # final tie-break: position in the code, never the label
        order = sorted(self.functions, key=lambda i: (nodes[i]['path'], nodes[i]['line_start'], i))
        self.position = {i: k for k, i in enumerate(order)}
        self.class_of = {e['target']: e['source'] for e in graph['edges'] if e['type'] == 'CLASS_CONTAINS'}
        self.named: dict[str, set[str]] = defaultdict(set)       # file → nodes it imports by name
        self.imports: dict[str, set[str]] = defaultdict(set)     # file → files it imports (from)
        for e in graph['edges']:
            if e['type'] == 'IMPORTS':
                source, target = nodes[e['source']]['path'], nodes[e['target']]
                self.named[source].add(target['id'])
                if target.get('path'):
                    self.imports[source].add(target['path'])
        self._hops: dict[str, dict[str, int]] = {}
        self._near: dict[tuple[str, str], tuple[int, int]] = {}

    def hops(self, file: str) -> dict[str, int]:
        """File → number of import steps from ``file`` (breadth first)."""
        if file not in self._hops:
            dist, queue = {file: 0}, deque([file])
            while queue:
                f = queue.popleft()
                for g in self.imports.get(f, ()):
                    if g not in dist:
                        dist[g] = dist[f] + 1
                        queue.append(g)
            self._hops[file] = dist
        return self._hops[file]

    def level(self, file: str, function: str) -> int:
        path = self.functions[function]['path']
        if path == file:
            return 0
        if {function, self.class_of.get(function)} & self.named.get(file, set()):
            return 1
        hops = self.hops(file).get(path)
        return UNREACHABLE if hops is None else 1 + hops

    def near(self, file: str, function: str) -> tuple[int, int]:
        if (file, function) not in self._near:
            a, b = file.split('/')[:-1], self.functions[function]['path'].split('/')[:-1]
            common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self._near[file, function] = (self.level(file, function), len(a) + len(b) - 2 * common)
        return self._near[file, function]

    def rank(self, file: str, functions, reverse_ties: bool = False) -> list[str]:
        sign = -1 if reverse_ties else 1
        return sorted(functions, key=lambda i: (*self.near(file, i), sign * self.position[i]))


def _groups(method: str, cands: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    """The method's candidates, as (source, ids) groups in the order it trusts them."""
    pycg = [i for i, s in cands.items() if 'pycg' in s]
    if method == 'ltb':
        return []
    if method == 'name':
        return [('name', [i for i, s in cands.items() if 'name' in s])]
    if method == 'pycg':
        return [('pycg', pycg)]
    return [('pycg', pycg),
            ('name', [i for i, s in cands.items() if 'pycg' not in s and 'arity' not in s]),
            ('arity', [i for i, s in cands.items() if 'arity' in s])]


def _kind(method: str, source: str, n: int, level: int, pycg_status: str) -> tuple:
    size = '1' if n == 1 else '2' if n == 2 else '3-5' if n <= 5 else '6+'
    return (source, size, 4 if level == UNREACHABLE else min(level, 3),
            method in (REFERENCE, STRONG) and pycg_status == 'outside')


def answer(method: str, cands: dict[str, list[str]], pycg_status: str, file: str, near: Proximity,
           reverse_ties: bool = False) -> dict:
    """Ranking, and the kind of its first answer (None: abstains). Not for the strong rule."""
    ranked, kind = [], None
    for source, ids in _groups(method, cands):
        ids = near.rank(file, ids, reverse_ties)
        if ids and kind is None:
            kind = _kind(method, source, len(ids), near.level(file, ids[0]), pycg_status)
        ranked += ids
    return {'ranked': ranked, 'kind': kind}


# ── the strong rule ───────────────────────────────────────────────────────

def call_form(site: dict) -> str:
    """'super', 'self' (``self.m()``, ``cls.m()``), 'object' (a call on another
    object) or 'other' (a plain name, a called result, getattr)."""
    kind, obj = site['callee_kind'], site['callee_obj']
    if kind == 'super':
        return 'super'
    if kind == 'self' or (kind == 'attribute' and obj == 'cls'):
        return 'self'
    return 'object' if kind == 'attribute' else 'other'


def source_of(sources: list[str]) -> str:
    """The group a candidate is in for (d) and for the strong rule's confidence."""
    return 'pycg' if 'pycg' in sources else 'arity' if 'arity' in sources else 'name'


class StrongRule:
    """The strong rule on one project's graph (see the module's docstring)."""

    def __init__(self, graph: dict):
        import features                  # here, not at the top: features imports this module
        self.graph = features.ProjectGraph(graph)
        self.near = self.graph._proximity
        self.call_sites = {s['id']: s for s in graph['call_sites']}

    def rank(self, site_id: str, cands: dict[str, list[str]], reverse_ties: bool = False) -> list[str]:
        g, s = self.graph, self.call_sites[site_id]
        form = call_form(s)
        caller = g.index.get(s['caller'])
        own, sup, sub = g._related(None if caller is None else g.class_of[caller]).T
        fits = g._accepts(candidates.arity_key(s))
        sign = -1 if reverse_ties else 1

        def key(i: str) -> tuple:
            k = g.index[i]
            if form == 'super':
                family = 0 if sup[k] else 1
            elif form == 'self':
                family = 0 if own[k] else 1 if sup[k] else 2 if sub[k] else 3
            else:
                family = 0
            return ('pycg' not in cands[i], 'arity' in cands[i], family, not fits[k],
                    form == 'object' and bool(own[k]), *self.near.near(s['path'], i), sign * self.near.position[i])
        return sorted(cands, key=key)

    def answer(self, site_id: str, cands: dict[str, list[str]], pycg_status: str,
               reverse_ties: bool = False) -> dict:
        ranked = self.rank(site_id, cands, reverse_ties)
        if not ranked:
            return {'ranked': [], 'kind': None}
        source = source_of(cands[ranked[0]])
        n = sum(source_of(x) == source for x in cands.values())
        level = self.near.level(self.call_sites[site_id]['path'], ranked[0])
        return {'ranked': ranked, 'kind': _kind(STRONG, source, n, level, pycg_status)}


def confidences(train: list[dict], answers: dict):
    """Answer → share of right answers of its kind on the training sites, (right + 1) / (n + 2)."""
    n, right = Counter(), Counter()
    for s in train:
        a = answers[evaluate.key(s)]
        if a['ranked']:
            n[a['kind']] += 1
            right[a['kind']] += a['ranked'][0] in s['labels']
    return lambda a: (right[a['kind']] + 1) / (n[a['kind']] + 2) if a['ranked'] else None


def rotation_predictions(sites: list[dict], answers: dict, fold_of: dict[str, int], k: int) -> list[dict]:
    """Per rotation: the predictions for its validation and test folds."""
    out = []
    for f in range(k):
        split = fold_split(fold_of, f, k)
        c = confidences([s for s in sites if split[s['project']] == 'train'], answers)
        out.append({evaluate.key(s): {'ranked': answers[evaluate.key(s)]['ranked'],
                                      'confidence': c(answers[evaluate.key(s)])}
                    for s in sites if split[s['project']] != 'train'})
    return out


def all_answers(work: Path, candidates_run: Path, sites: list[dict], reverse_ties: bool = False) -> dict:
    """Method → (project, site id) → answer. Library-only sites keep the first candidate only."""
    cands = candidates.load(candidates_run)
    status = {evaluate.key(r): r['pycg'] for r in candidates.load_rows(candidates_run)[0]}
    out: dict = {m: {} for m in METHODS}
    by_project = defaultdict(list)
    for s in sites:
        by_project[s['project']].append(s)
    for project, mine in by_project.items():
        graph = json.loads((work / 'data' / project / 'graph.json').read_text(encoding='utf-8'))
        near, strong = Proximity(graph), StrongRule(graph)
        for s in mine:
            k = evaluate.key(s)
            for m in METHODS:
                a = (strong.answer(s['site_id'], cands[k], status[k], reverse_ties) if m == STRONG
                     else answer(m, cands[k], status[k], s['path'], near, reverse_ties))
                out[m][k] = {**a, 'ranked': a['ranked'][:1]} if s['library'] else a
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    ap.add_argument('--name', default='step2-baselines')
    args = ap.parse_args(argv)
    work, cand = args.work.expanduser(), args.candidates.expanduser()

    fold_of, k = evaluate.load_folds(work)
    sites = evaluate.load_sites(work, cand)
    project = [s for s in sites if not s['library']]
    answers = all_answers(work, cand, sites)
    flipped = all_answers(work, cand, project, reverse_ties=True)
    preds = {m: rotation_predictions(sites, answers[m], fold_of, k) for m in METHODS}
    r = evaluate.report(sites, {m: p.__getitem__ for m, p in preds.items()}, fold_of, k,
                        reference=REFERENCE)
    for m in METHODS:
        r['methods'][m]['top1_reversed_ties'] = evaluate.ranking(project, flipped[m])['top1']

    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')}
    out = runs.create(work, args.name, {'candidates_run': cand.name, 'methods': METHODS,
                                        'precision_targets': [.9, .8, .95]}, inputs)
    for m in METHODS:
        with open(out / f'predictions-{m}.jsonl', 'w', encoding='utf-8') as f:
            for s in sites:
                key, fold = evaluate.key(s), s['fold']
                f.write(json.dumps({
                    'project': key[0], 'site_id': key[1], 'fold': fold, 'library': s['library'],
                    **answers[m][key],
                    'confidence': preds[m][fold][key]['confidence'],                       # tested here
                    'confidence_as_val': preds[m][(fold - 1) % k][key]['confidence']}) + '\n')
    (out / 'report.json').write_text(json.dumps(r, indent=1) + '\n')
    text = evaluate.markdown(r, 'Rule baselines') + '\nTop-1 with path/line ties reversed: ' + ', '.join(
        f'{m} {r["methods"][m]["top1_reversed_ties"]:.1%}' for m in METHODS) + '\n'
    (out / 'report.md').write_text(text)
    print(text)
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
