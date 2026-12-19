"""
Model inputs of one project: graph, numbers and texts. Static information only.

Read here: ``graph.json``, the candidates (candidates.py) and the source code.
Never read: ``labels.jsonl``, ``runtime_edges.jsonl``, ``cv_examples.jsonl``.
Of a call site only ``SITE_FIELDS`` are kept. That also leaves out LTB's own
answer for the site (status, target, rule): it is static, but it *is* the
answer at the ``resolved_edge`` training sites and never there in evaluation.

  ProjectGraph.node_features   per node: kind, arity, parent class, fan-in/out
  ProjectGraph.site            per call site: the caller, the candidates, what
                               is known of each pair, PyCG's status
  project_texts                per node and per site: the text embed.py encodes

Nodes: the Python ones and the externals that Python code calls. Fan-in/out
depend on the CALLS edges the model may see, so they are computed on request,
after masking, and never stored.
"""

from __future__ import annotations

import json
import textwrap
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import candidates
import numpy as np
from baselines import UNREACHABLE, Proximity

KINDS = ('FILE', 'FUNCTION', 'METHOD', 'CONSTRUCTOR', 'CLASS', 'EXTERNAL')
ARITY = ('min_positional', 'max_positional', 'has_varargs', 'has_varkw', 'keyword_names', 'required_keyword_only')
NODE_FEATURES = [*KINDS, *ARITY, 'in_class', 'bases', 'subclasses', 'fan_in', 'fan_out']
PAIR_FEATURES = [*(f'from_{s}' for s in candidates.SOURCES), 'accepts_arguments',
                 'same_class', 'in_superclass', 'in_subclass',
                 'same_file', 'imported_by_name', 'import_steps', 'not_imported']
PYCG_STATUS = ('project', 'outside', 'unresolved', 'unmatched')
SITE_FEATURES = [f'pycg_{s}' for s in PYCG_STATUS]
SITE_FIELDS = ('path', 'caller', 'line', 'col', 'end_line', 'end_col',
               'n_args', 'kwarg_names', 'has_star_args', 'has_star_kwargs')
CONTEXT = 3      # lines of code before and after the call in its text


@dataclass
class Site:
    """One call site, as row numbers into the project's nodes."""
    site_id: str
    caller: int
    candidates: np.ndarray      # [c]
    pairs: np.ndarray           # [c, len(PAIR_FEATURES)]
    site: np.ndarray            # [len(SITE_FEATURES)]

    def arrays(self) -> tuple[np.ndarray, ...]:
        return np.array([self.caller]), self.candidates, self.pairs, self.site


class ProjectGraph:
    def __init__(self, graph: dict):
        python = {n['id'] for n in graph['nodes'] if n.get('language') == 'python'}
        called = {e['target'] for e in graph['edges'] if e['type'] == 'CALLS' and e['source'] in python}
        # by id: LTB writes one external twice (names ``_`` and ``$``, same id)
        self.nodes = [n for n in {n['id']: n for n in graph['nodes']}.values()
                      if n['id'] in python or (n['type'] == 'EXTERNAL' and n['id'] in called)]
        self.ids = [n['id'] for n in self.nodes]
        self.index = {i: k for k, i in enumerate(self.ids)}
        self.sites = {s['id']: {k: s[k] for k in SITE_FIELDS} for s in graph['call_sites']}

        kept = [e for e in graph['edges'] if e['source'] in self.index and e['target'] in self.index]
        by_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for e in kept:
            by_type[e['type']].append((self.index[e['source']], self.index[e['target']]))
        self.class_of = self._enclosing_classes()
        # LTB ties a method to the wrong class when a file defines the class name twice
        by_type['CLASS_CONTAINS'] = [(c, k) for k, c in enumerate(self.class_of)
                                     if c is not None and self.nodes[k]['type'] in ('METHOD', 'CONSTRUCTOR', 'CLASS')]
        self.edges = {t: np.array(pairs, dtype=np.int64).T for t, pairs in sorted(by_type.items()) if pairs}
        # the call site behind each CALLS edge, in the order of edges['CALLS']
        self.call_sites = [e['call_site'] for e in kept if e['type'] == 'CALLS']

        self.bases, self.subclasses = defaultdict(set), defaultdict(set)
        for child, base in self.edges.get('INHERITS', np.empty((2, 0), dtype=np.int64)).T.tolist():
            self.bases[child].add(base)
            self.subclasses[base].add(child)
        self._static = self._static_features()
        self._accepts = cache(self._accepts_arguments)
        self._related = cache(self._class_relation)
        self._proximity = Proximity(graph)
        self._imported = cache(self._import_proximity)

    def _enclosing_classes(self) -> list[int | None]:
        """Node → the innermost class around it, by line range (None: in no class).
        The graph's own edges tie a nested function to its file only."""
        in_file: dict[str, list[int]] = defaultdict(list)
        for k, n in enumerate(self.nodes):
            if n['type'] == 'CLASS':
                in_file[n['path']].append(k)

        def around(k: int) -> int | None:
            n = self.nodes[k]
            if n['type'] in ('FILE', 'EXTERNAL'):
                return None
            outer = [c for c in in_file[n['path']] if c != k
                     and self.nodes[c]['line_start'] <= n['line_start'] and n['line_end'] <= self.nodes[c]['line_end']]
            return max(outer, key=lambda c: self.nodes[c]['line_start'], default=None)

        return [around(k) for k in range(len(self.nodes))]

    # ── numbers ───────────────────────────────────────────────────────────

    def _static_features(self) -> np.ndarray:
        """Everything but fan-in/out, whose two columns stay 0 here."""
        x = np.zeros((len(self.nodes), len(NODE_FEATURES)), dtype=np.float32)
        col = {name: i for i, name in enumerate(NODE_FEATURES)}
        for k, n in enumerate(self.nodes):
            x[k, col[n['type']]] = 1
            for name in ARITY if n.get('arity') else ():
                v = n['arity'][name]
                x[k, col[name]] = np.log1p(len(v) if isinstance(v, list) else v or 0) if not isinstance(v, bool) else v
            cls = k if n['type'] == 'CLASS' else self.class_of[k]
            x[k, col['in_class']] = self.class_of[k] is not None
            if cls is not None:
                x[k, col['bases']] = np.log1p(len(self.bases.get(cls, ())))
                x[k, col['subclasses']] = np.log1p(len(self.subclasses.get(cls, ())))
        return x

    def node_features(self, keep: np.ndarray | None = None) -> np.ndarray:
        """[nodes, NODE_FEATURES]. ``keep``: which CALLS edges the model sees (default: all)."""
        x = self._static.copy()
        calls = self.edges.get('CALLS', np.empty((2, 0), dtype=np.int64))
        calls = calls if keep is None else calls[:, keep]
        for name, end in (('fan_out', calls[0]), ('fan_in', calls[1])):
            x[:, NODE_FEATURES.index(name)] = np.log1p(np.bincount(end, minlength=len(self.nodes)))
        return x

    def _accepts_arguments(self, key: str) -> np.ndarray:
        return np.array([bool(n.get('arity')) and candidates.arity_fits(n['arity'], key) for n in self.nodes])

    def _reach(self, cls: int, step: dict[int, set[int]]) -> set[int]:
        seen, todo = set(), [cls]
        while todo:
            for c in step.get(todo.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
        return seen - {cls}

    def _class_relation(self, cls: int | None) -> np.ndarray:
        """[nodes, 3]: is the node in this class, in a superclass, in a subclass of it?"""
        if cls is None:
            return np.zeros((len(self.nodes), 3), dtype=bool)
        groups = ({cls}, self._reach(cls, self.bases), self._reach(cls, self.subclasses))
        return np.array([[c in g for g in groups] for c in self.class_of])

    def _import_proximity(self, file: str) -> np.ndarray:
        """[nodes, 4]: how near each function is to this file, as baseline (d) sees it."""
        x = np.zeros((len(self.nodes), 4), dtype=np.float32)
        for k, i in enumerate(self.ids):
            if i in self._proximity.functions:
                level = self._proximity.level(file, i)
                x[k] = (level == 0, level == 1, np.log1p(level - 1) if 2 <= level < UNREACHABLE else 0,
                        level == UNREACHABLE)
        return x

    def site(self, row: dict, arity: dict[str, list[str]]) -> Site:
        """``row`` of candidates.jsonl, ``arity`` = the project's table of arity.json."""
        s = self.sites[row['site_id']]
        found = row['candidates']
        at = np.array([self.index[i] for i in found or arity[row['arity_key']]], dtype=np.int64)
        x = np.zeros((len(at), len(PAIR_FEATURES)), dtype=np.float32)
        if found:
            for k, sources in enumerate(found.values()):
                x[k, [candidates.SOURCES.index(y) for y in sources]] = 1
        else:
            x[:, PAIR_FEATURES.index('from_arity')] = 1
        first = PAIR_FEATURES.index('accepts_arguments')
        caller = self.index[s['caller']]
        x[:, first] = self._accepts(candidates.arity_key(s))[at]
        x[:, first + 1:first + 4] = self._related(self.class_of[caller])[at]
        x[:, first + 4:] = self._imported(s['path'])[at]
        status = np.array([row['pycg'] == v for v in PYCG_STATUS], dtype=np.float32)
        return Site(row['site_id'], caller, at, x, status)


# ── texts ─────────────────────────────────────────────────────────────────

def _lines(repo: Path, path: str) -> list[str]:
    text = (repo / path).read_bytes().decode('utf-8', 'replace')
    return text.replace('\r\n', '\n').replace('\r', '\n').split('\n')


def _first_line(node: dict) -> int:
    """Of a file: 1. Of a definition: its first decorator, else its ``def`` / ``class`` line."""
    return node.get('decorated_line_start') or node.get('line_start', 1)


def node_texts(graph: ProjectGraph, repo: Path) -> dict[str, str]:
    """Function: its source, decorators included. Class, file: its source with every
    definition inside cut to its first line. Both under a ``# path qualname``
    line. External: its name."""
    inside: dict[str, list[dict]] = defaultdict(list)
    for n in graph.nodes:
        if n['type'] not in ('FILE', 'EXTERNAL'):
            inside[n['path']].append(n)
    read = cache(lambda path: _lines(repo, path))
    out = {}
    for n in graph.nodes:
        if n['type'] == 'EXTERNAL':
            out[n['id']] = f'{n["qualifier"]}.{n["name"]}' if n.get('qualifier') else n['name']
            continue
        lines = read(n['path'])
        first, last = _first_line(n), n.get('line_end', len(lines))
        hidden: set[int] = set()
        if n['type'] in ('FILE', 'CLASS'):
            inner = [d for d in inside[n['path']] if d is not n
                     and (n['type'] == 'FILE' or n['line_start'] < d['line_start'] <= n['line_end'])]
            for d in inner:
                hidden.update(range(_first_line(d), d['line_end'] + 1))
            hidden -= {d['line_start'] for d in inner}
        body = '\n'.join(lines[k - 1] for k in range(first, last + 1) if k not in hidden)
        out[n['id']] = f'# {n["path"]} {n.get("qualname") or ""}'.rstrip() + '\n' + textwrap.dedent(body)
    return out


def site_texts(graph: ProjectGraph, site_ids: list[str], repo: Path) -> dict[str, str]:
    """The whole call expression, then the lines around it."""
    read = cache(lambda path: _lines(repo, path))
    out = {}
    for i in site_ids:
        s = graph.sites[i]
        lines = read(s['path'])
        call = [x.encode() for x in lines[s['line'] - 1:s['end_line']]]
        call[-1] = call[-1][:s['end_col']]          # columns count bytes; the end first: it may be one line
        call[0] = call[0][s['col']:]
        around = '\n'.join(lines[max(0, s['line'] - 1 - CONTEXT):s['end_line'] + CONTEXT])
        out[i] = b'\n'.join(call).decode() + '\n' + textwrap.dedent(around).rstrip('\n')
    return out


# ── projects ──────────────────────────────────────────────────────────────

@dataclass
class Project:
    name: str
    graph: ProjectGraph
    sites: list[Site]


def projects(work: Path, candidates_run: Path) -> Iterator[Project]:
    """Every project with its sites, in the order of ``candidates.jsonl``."""
    rows, arity = candidates.load_rows(candidates_run)
    by_project: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_project[r['project']].append(r)
    for name, mine in by_project.items():
        graph = ProjectGraph(json.loads((work / 'data' / name / 'graph.json').read_text(encoding='utf-8')))
        yield Project(name, graph, [graph.site(r, arity[name]) for r in mine])


def project_texts(work: Path, p: Project) -> dict[str, dict[str, str]]:
    repo = work / 'repos' / p.name
    return {'nodes': node_texts(p.graph, repo), 'sites': site_texts(p.graph, [s.site_id for s in p.sites], repo)}
