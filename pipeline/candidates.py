"""
Candidate targets for every call site, from static information only.

    python pipeline/candidates.py --work ~/dl_work --pycg <run dir of pycg_run.py> --name step1-candidates

The candidates come from ``graph.json`` and PyCG's documents alone. The labels
only say *which* sites to write (project, site id): every example, plus the
executed unresolved non-test sites that reached only library code
(``label_kind`` in ``labels.jsonl``), which the precision-coverage curve needs.
The output does not say which of the two a site is.

Sources (a candidate keeps all that gave it):
  name   Python function / method / constructor with the called name
  class  the called name is a Python class: its ``__init__``, own or inherited
  pycg   a target PyCG reports at exactly this position
  arity  only if the three above give nothing: every Python function that
         accepts the arguments of the call

Output: ``candidates.jsonl`` (per site: candidates with sources, PyCG's status)
and ``arity.json`` (project → arity key → functions; many sites share a key).
``load()`` joins the two.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import pycg_run
import runs
from dataset import ok_projects

SOURCES = ('name', 'class', 'pycg', 'arity')
_CLASS = ('CLASS', 'INTERFACE')


def arity_key(site: dict) -> str:
    """The arguments of a call, as far as the arity rule looks at them."""
    return json.dumps([site['n_args'], sorted(site['kwarg_names']),
                       bool(site['has_star_args']), bool(site['has_star_kwargs'])])


def arity_fits(arity: dict, key: str) -> bool:
    """Can a function with this signature (``self`` excluded) take these arguments?"""
    n_args, kwargs, star_args, star_kwargs = json.loads(key)
    if not arity['has_varargs'] and n_args > arity['max_positional']:
        return False
    if not arity['has_varkw'] and not set(kwargs) <= set(arity['keyword_names']):
        return False
    required_kw = arity['required_keyword_only']
    if not star_kwargs and not set(required_kw) <= set(kwargs):
        return False
    return star_args or star_kwargs or n_args + len(kwargs) >= arity['min_positional'] + len(required_kw)


class ProjectCandidates:
    """The candidate rules on one project's graph (and PyCG's answers for it)."""

    def __init__(self, graph: dict, pycg: dict | None = None, python_only: bool = True):
        self.pycg = pycg or {}
        nodes = sorted((n for n in graph['nodes'] if not python_only or n.get('language') == 'python'),
                       key=lambda n: (n.get('path') or '', n.get('line_start') or 0, n['id']))
        self.functions = [n for n in nodes if n['type'] in pycg_run.CALLABLE]
        self.order = {n['id']: i for i, n in enumerate(self.functions)}
        self.by_name: dict[str, list[str]] = defaultdict(list)
        for n in self.functions:
            self.by_name[n['name']].append(n['id'])
        self.classes: dict[str, list[str]] = defaultdict(list)
        for n in nodes:
            if n['type'] in _CLASS:
                self.classes[n['name']].append(n['id'])
        inits = {n['id'] for n in self.functions if n['name'] == '__init__'}
        self.own_init: dict[str, str] = {}
        self.bases: dict[str, list[str]] = defaultdict(list)
        for e in graph['edges']:
            if e['type'] == 'CLASS_CONTAINS' and e['target'] in inits:
                self.own_init.setdefault(e['source'], e['target'])
            elif e['type'] == 'INHERITS':
                self.bases[e['source']].append(e['target'])
        self.arity_candidates = cache(self._arity_candidates)

    def init_of(self, cls: str, seen: set[str] | None = None) -> str | None:
        """The ``__init__`` a class uses: its own, else the first one found
        depth-first, left to right, through INHERITS (close to Python's MRO)."""
        seen = set() if seen is None else seen
        if cls in seen:
            return None
        seen.add(cls)
        if cls in self.own_init:
            return self.own_init[cls]
        return next((i for i in (self.init_of(b, seen) for b in self.bases.get(cls, ())) if i), None)

    def _arity_candidates(self, key: str) -> list[str]:
        return [n['id'] for n in self.functions if n.get('arity') and arity_fits(n['arity'], key)]

    def for_site(self, site: dict) -> dict:
        """``site`` is a row of the graph's ``call_sites[]``: it has no runtime field."""
        name = site['callee_name']
        at = self.pycg.get(pycg_run.position(site), {'targets': (), 'status': 'unmatched'})
        found = {'name': self.by_name.get(name, ()) if name else (),
                 'class': [i for i in map(self.init_of, self.classes.get(name, ())) if i] if name else (),
                 'pycg': at['targets']}
        ids = sorted({i for s in found.values() for i in s}, key=lambda i: self.order[i])
        return {'candidates': {i: [s for s in found if i in found[s]] for i in ids},
                'arity_key': None if ids else arity_key(site),
                'pycg': at['status']}


def sites_to_cover(data: Path, dataset: Path) -> dict[str, list[str]]:
    """Project → site ids: the dataset's examples, then the library-only sites."""
    out: dict[str, list[str]] = {n: [] for n in ok_projects(data)}
    with open(dataset / 'cv_examples.jsonl', encoding='utf-8') as f:
        for e in map(json.loads, f):
            out[e['project']].append(e['site_id'])
    for n in out:
        out[n] += [r['site_id'] for r in library_rows(data / n)]
    return out


def library_rows(project_dir: Path) -> list[dict]:
    """Executed, unresolved, non-test sites whose runtime callees are all library code."""
    with open(project_dir / 'labels.jsonl', encoding='utf-8') as f:
        return [r for r in map(json.loads, f) if r['label_kind'] == 'library'
                and r['ltb_status'] in ('external', 'dynamic') and not r['is_test_code']]


def build(data: Path, dataset: Path, pycg_dir: Path) -> tuple[list[dict], dict]:
    with open(pycg_dir / 'projects.jsonl', encoding='utf-8') as f:
        roots = {r['project']: r['root'] for r in map(json.loads, f)}
    rows, arity = [], {}
    for project, ids in sites_to_cover(data, dataset).items():
        graph = json.loads((data / project / 'graph.json').read_text(encoding='utf-8'))
        doc = json.loads((pycg_dir / f'{project}.json').read_text(encoding='utf-8'))
        rules = ProjectCandidates(graph, pycg_run.site_targets(doc, roots[project], graph))
        site_of = {s['id']: s for s in graph['call_sites']}
        mine = [{'project': project, 'site_id': i, **rules.for_site(site_of[i])} for i in ids]
        arity[project] = {k: rules.arity_candidates(k) for k in sorted({r['arity_key'] for r in mine if r['arity_key']})}
        rows += mine
    return rows, arity


def save(out: Path, rows: list[dict], arity: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'candidates.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    (out / 'arity.json').write_text(json.dumps(arity) + '\n')


def load_rows(run: Path) -> tuple[list[dict], dict]:
    with open(run / 'candidates.jsonl', encoding='utf-8') as f:
        return [json.loads(line) for line in f], json.loads((run / 'arity.json').read_text())


def load(run: Path) -> dict[tuple[str, str], dict[str, list[str]]]:
    """(project, site id) → {candidate node id: sources}, in (path, line) order."""
    rows, arity = load_rows(run)
    return {(r['project'], r['site_id']):
            r['candidates'] or {i: ['arity'] for i in arity[r['project']][r['arity_key']]} for r in rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='batch.py work directory')
    ap.add_argument('--pycg', required=True, type=Path, help='run directory of pycg_run.py')
    ap.add_argument('--name', default='step1-candidates')
    args = ap.parse_args(argv)
    work, pycg_dir = args.work.expanduser(), args.pycg.expanduser()
    rows, arity = build(work / 'data', work / 'dataset', pycg_dir)
    inputs = {f'data/{n}/graph.json': work / 'data' / n / 'graph.json' for n in ok_projects(work / 'data')}
    inputs |= {f'pycg/{p.name}': p for p in sorted(pycg_dir.glob('*.json*'))}
    out = runs.create(work, args.name, {'pycg_run': pycg_dir.name, 'python_only': True}, inputs)
    save(out, rows, arity)
    print(f'{len(rows)} sites\n{out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
