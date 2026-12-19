"""
Align runtime traces (ltb_trace) with LTB's static call sites → labelled data.

    python pipeline/align.py --graph out/graph.json --traces out/traces --out out

Writes
    labels.jsonl         one row per LTB call site that ran at least once
    runtime_edges.jsonl  function-to-function runtime call graph (node ids)
    stats.json           alignment / coverage / label statistics

A row is a **dataset row** (``dataset_row: true``) when LTB left the site
unresolved (``external`` / ``dynamic``) and at runtime it reached at least one
project function. Its label is ``runtime_callees`` (a *set*: polymorphic sites
have several). ``resolved`` sites that ran are kept too: they measure LTB's
precision (``ltb_correct``) and can serve as extra training signal.

Matching rules (see docs/CALL_SITES.md):
  callee → node   (path, co_firstlineno) == (path, decorated_line_start),
                  confirmed by qualname; else unique (path, qualname)
  call   → site   exact (path, line, end_line, col, end_col), except the hidden
                  ``__exit__`` call of a ``with`` block (``is_hidden_exit``)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

_CALLABLE = {'FUNCTION', 'METHOD', 'CONSTRUCTOR'}
_LABEL_ROLES = {'direct', 'init', 'partial', 'call', 'unknown'}   # not new/metacall


def load_traces(trace_dir: Path) -> tuple[list[dict], list[dict]]:
    headers, records = [], []
    for path in sorted(Path(trace_dir).glob('trace.*.jsonl')):
        with open(path, encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                if 'header' in obj:
                    headers.append(obj['header'])
                else:
                    obj['backend'] = headers[-1]['backend'] if headers else None
                    records.append(obj)
    return headers, records


class NodeIndex:
    """Runtime code identity → LTB node id."""

    def __init__(self, graph: dict):
        self.by_line: dict[tuple[str, int], list[dict]] = defaultdict(list)
        self.by_qualname: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self.file_node: dict[str, str] = {}
        self.classes: dict[tuple[str, str], str] = {}
        self.nodes = {n['id']: n for n in graph['nodes']}
        for n in graph['nodes']:
            if n['type'] == 'FILE':
                self.file_node[n['path']] = n['id']
            if n.get('qualname'):
                if n.get('decorated_line_start') is not None:
                    self.by_line[(n['path'], n['decorated_line_start'])].append(n)
                self.by_qualname[(n['path'], n['qualname'])].append(n)
                if n['type'] == 'CLASS':
                    self.classes.setdefault((n['path'], n['qualname']), n['id'])

    def lookup(self, path: str, qualname: str, firstlineno: int | None) -> tuple[str | None, str]:
        """(node_id, how). how: line | qualname | lambda | comprehension |
        module | class_body | missing."""
        if qualname.endswith('<lambda>'):
            return None, 'lambda'
        if qualname.endswith(('<listcomp>', '<genexpr>', '<setcomp>', '<dictcomp>')):
            return None, 'comprehension'
        if qualname == '<module>':
            return self.file_node.get(path), 'module'
        cands = self.by_line.get((path, firstlineno), []) if firstlineno else []
        exact = [n for n in cands if n['qualname'] == qualname]
        if len(exact) == 1:
            return exact[0]['id'], 'line'
        byq = self.by_qualname.get((path, qualname), [])
        callables = [n for n in byq if n['type'] in _CALLABLE]
        if len(callables) == 1:
            return callables[0]['id'], 'qualname'
        if any(n['type'] == 'CLASS' for n in byq):
            return None, 'class_body'
        return None, 'missing'


def is_hidden_exit(rec: dict, site: dict) -> bool:
    """CPython gives the ``__exit__`` call that ends ``with f():`` the position
    of ``f()``, so it would pass for a callee of ``f()``. By name only: an alias
    (``__exit__ = close``) is not seen, and a wrapper's ``fn(*a)`` around an
    ``__exit__`` is taken for one. Neither occurs at a call site of the dataset."""
    exits = ('__exit__', '__aexit__')
    if site['callee_name'] in exits:
        return False
    names = [ref[2] or ref[1] for ref in (rec['callee'], rec.get('unwrapped')) if ref]
    return any(n.rsplit('.', 1)[-1] in exits for n in names)


def align(graph: dict, records: list[dict], unwrap: bool = True,
          test_roots: tuple[str, ...] = ()) -> tuple[list[dict], list[dict], dict]:
    nodes = NodeIndex(graph)
    sites = {(s['path'], s['line'], s['end_line'], s['col'], s['end_col']): s
             for s in graph.get('call_sites', [])}
    graph_files = set(nodes.file_node)

    obs: dict[str, dict] = {}                       # site id → accumulated observation
    edges: Counter = Counter()
    st: Counter = Counter()
    callee_how: Counter = Counter()
    backends: Counter = Counter()
    lost_examples: list[dict] = []

    def site_obs(site: dict) -> dict:
        return obs.setdefault(site['id'], {
            'site': site, 'count': 0,
            'callees': Counter(), 'direct_callees': Counter(), 'aux_callees': Counter(),
            'library_callees': Counter(), 'unmapped_callees': Counter(),
            'instantiated': Counter(),
        })

    for rec in records:
        n = rec['count']
        backends[rec.get('backend')] += n
        st['observations'] += n
        caller_path, caller_q, caller_line = rec['caller']
        line, end_line, col, end_col = rec['pos']

        if caller_path not in graph_files:
            st['drop_caller_file_not_in_graph'] += n
            continue
        site = sites.get((caller_path, line, end_line, col, end_col))

        # ── callee identity ──
        kind, c_path, c_q, c_line = rec['callee']
        callee_node, how = None, 'library'
        if kind == 'py':
            callee_node, how = nodes.lookup(c_path, c_q, c_line)
            if callee_node and nodes.nodes[callee_node]['type'] == 'FILE':
                callee_node, how = None, 'module'
        elif kind == 'c':
            how = 'c'
        label_node = callee_node
        if unwrap and rec.get('unwrapped') and rec['unwrapped'][0] == 'py':
            u_node, _ = nodes.lookup(*rec['unwrapped'][1:])
            if u_node:
                label_node = u_node
        callee_how[how] += n

        # ── runtime edge (function level, for PyCG/JARVIS-style comparison) ──
        if label_node and rec['role'] in _LABEL_ROLES:
            caller_node = site['caller'] if site else nodes.lookup(caller_path, caller_q, caller_line)[0]
            if caller_node:
                edges[(caller_node, label_node)] += n

        if site is not None and is_hidden_exit(rec, site):
            site = None
        if site is None:
            # Implicit calls have no syntactic site: class bodies
            # (__build_class__), decorator application, the __exit__ of a
            # with block, 3.12's super() inside LOAD_SUPER_ATTR. Only a
            # *project* callee lost here is a real alignment failure.
            if label_node and rec['role'] in _LABEL_ROLES:
                st['drop_no_site_project_callee'] += n
                lost_examples.append({'caller': rec['caller'], 'pos': rec['pos'],
                                      'callee': rec['callee']})
            else:
                st['drop_no_site_other_callee'] += n
            continue
        st['aligned'] += n
        o = site_obs(site)
        o['count'] += n
        if rec.get('cls'):
            cls_node = nodes.classes.get((rec['cls'][1], rec['cls'][2]))
            if cls_node:
                o['instantiated'][cls_node] += n
        if kind != 'py':
            o['library_callees'][f'{kind}:{c_path}'] += n
        elif rec['role'] not in _LABEL_ROLES:
            if label_node:
                o['aux_callees'][label_node] += n
        elif label_node:
            st['aligned_project'] += n
            o['callees'][label_node] += n
            if callee_node and callee_node != label_node:
                o['direct_callees'][callee_node] += n
        elif how == 'library':
            o['library_callees'][f'py:{c_path}:{c_q}'] += n
        else:
            o['unmapped_callees'][f'{how}:{c_q}'] += n

    rows = []
    for o in obs.values():
        s = o['site']
        callees = sorted(o['callees'])
        label_kind = ('project' if callees
                      else 'unmapped' if o['unmapped_callees']
                      else 'library' if o['library_callees']
                      else 'aux_only')
        ltb_correct = None
        if s['status'] == 'resolved' and (callees or o['instantiated']):
            # A class target is right when that class is what got
            # instantiated, whichever (possibly inherited) __init__ ran.
            ltb_correct = s['target'] in o['callees'] or s['target'] in o['instantiated']
        rows.append({
            'site_id': s['id'],
            'path': s['path'],
            'line': s['line'], 'col': s['col'],
            'end_line': s['end_line'], 'end_col': s['end_col'],
            'caller': s['caller'],
            'callee_name': s['callee_name'],
            'callee_obj': s['callee_obj'],
            'callee_kind': s['callee_kind'],
            'callee_binding': s['callee_binding'],
            'text': s['text'],
            'ltb_status': s['status'],
            'ltb_target': s['target'],
            'ltb_rule': s['rule'],
            'ltb_correct': ltb_correct,
            'observations': o['count'],
            'label_kind': label_kind,
            'runtime_callees': callees,
            'runtime_callee_qualnames': [nodes.nodes[c].get('qualname') for c in callees],
            'callee_counts': dict(o['callees']),
            'direct_callees': sorted(o['direct_callees']),     # wrappers, when unwrapped
            'aux_callees': sorted(o['aux_callees']),           # __new__ / metaclass __call__
            'instantiated_classes': sorted(o['instantiated']),
            'library_callees': dict(o['library_callees']),
            'unmapped_callees': dict(o['unmapped_callees']),
            'dataset_row': s['status'] in ('external', 'dynamic') and label_kind == 'project',
            'is_test_code': is_test_path(s['path'], test_roots),
        })
    rows.sort(key=lambda r: (r['path'], r['line'], r['col']))

    edge_rows = [{'source': a, 'target': b, 'count': c} for (a, b), c in sorted(edges.items())]
    stats = _stats(graph, rows, st, callee_how, backends, edge_rows)
    stats['observations']['lost_project_call_examples'] = lost_examples[:20]
    return rows, edge_rows, stats


def is_test_path(path: str, test_roots: tuple[str, ...] = ()) -> bool:
    """The call site lives in test code: pytest conventions (any case, e.g.
    Pillow's ``Tests/``), or under a declared test root (e.g. celery's ``t/``)."""
    if any(path == r or path.startswith(r.rstrip('/') + '/') for r in test_roots if r):
        return True
    parts = path.lower().split('/')
    name = parts[-1]
    return (any(p in ('test', 'tests', 'testing') for p in parts[:-1])
            or name.startswith('test_') or name.endswith('_test.py')
            or name in ('conftest.py', 'tests.py', 'test.py'))


def headroom(rows: list[dict]) -> dict:
    """LTB-as-is recall on executed sites that reach project code.

    P = executed sites with >= 1 project runtime callee (label_kind=project).
      site recall  = |resolved and target in runtime set| / |P|
      edge recall  = |(site, callee) pairs equal to LTB's target| / |pairs in P|
                     (a polymorphic site has several pairs; LTB gives one)
      weighted     = site recall weighted by runtime observation count
    headroom = 1 - site recall: the share a completion model can still win.
    Resolved sites that ran only into library code are LTB false positives;
    they are outside P and reported apart.
    """
    P = [r for r in rows if r['label_kind'] == 'project']
    correct = [r for r in P if r['ltb_status'] == 'resolved' and r['ltb_correct']]
    wrong = [r for r in P if r['ltb_status'] == 'resolved' and not r['ltb_correct']]
    unresolved = [r for r in P if r['ltb_status'] != 'resolved']
    pairs = sum(len(r['runtime_callees']) for r in P)
    pair_hits = sum(1 for r in correct)            # LTB's single target, counted once
    w_total = sum(r['observations'] for r in P)
    w_hit = sum(r['observations'] for r in correct)
    site_recall = len(correct) / len(P) if P else 0.0
    return {
        'sites_into_project': len(P),
        'ltb_correct': len(correct),
        'ltb_wrong': len(wrong),
        'ltb_unresolved': len(unresolved),
        'site_recall': round(site_recall, 4) if P else None,
        'headroom': round(1 - site_recall, 4) if P else None,
        'edge_recall': round(pair_hits / pairs, 4) if pairs else None,
        'weighted_recall': round(w_hit / w_total, 4) if w_total else None,
        'unresolved_by_callee_kind': dict(Counter(r['callee_kind'] for r in unresolved)),
        'unresolved_by_binding': dict(Counter(str(r['callee_binding']) for r in unresolved)),
        'resolved_into_library_only': sum(
            1 for r in rows if r['ltb_status'] == 'resolved' and r['label_kind'] == 'library'),
    }


def _stats(graph, rows, st, callee_how, backends, edge_rows) -> dict:
    all_sites = graph.get('call_sites', [])
    by_status_total = Counter(s['status'] for s in all_sites)
    by_status_run = Counter(r['ltb_status'] for r in rows)
    ds = [r for r in rows if r['dataset_row']]
    resolved_checked = [r for r in rows if r['ltb_correct'] is not None]
    obs_total = st['observations'] or 1
    return {
        'observations': {
            'total': st['observations'],
            'aligned_to_site': st['aligned'],
            'alignment_rate': round(st['aligned'] / obs_total, 4),
            # Of the observations that reached a project function: the share
            # that found its site. This is the number to report as alignment.
            'project_callee_alignment_rate': (
                round(st['aligned_project'] / (st['aligned_project'] + st['drop_no_site_project_callee']), 4)
                if (st['aligned_project'] + st['drop_no_site_project_callee']) else None),
            'dropped': {
                'caller_file_not_in_graph': st['drop_caller_file_not_in_graph'],
                'no_site_project_callee': st['drop_no_site_project_callee'],
                'no_site_other_callee': st['drop_no_site_other_callee'],
            },
            'callee_identity': dict(callee_how),
            'backends': {str(k): v for k, v in backends.items()},
        },
        'sites': {
            'total': len(all_sites),
            'by_status': dict(by_status_total),
            'executed': len(rows),
            'executed_by_status': dict(by_status_run),
            'label_kind': dict(Counter(r['label_kind'] for r in rows)),
        },
        'dataset': {
            'rows': len(ds),
            'polymorphic_rows': sum(1 for r in ds if len(r['runtime_callees']) >= 2),
            'by_callee_kind': dict(Counter(r['callee_kind'] for r in ds)),
            'by_callee_binding': dict(Counter(str(r['callee_binding']) for r in ds)),
            'external_sites_executed_with_library_callee': sum(
                1 for r in rows if r['ltb_status'] == 'external' and r['label_kind'] == 'library'),
        },
        'ltb_resolved_precision': {
            'checked': len(resolved_checked),
            'correct': sum(1 for r in resolved_checked if r['ltb_correct']),
            'precision': (round(sum(1 for r in resolved_checked if r['ltb_correct'])
                                / len(resolved_checked), 4) if resolved_checked else None),
        },
        'runtime_edges': len(edge_rows),
        'headroom': {
            'all': headroom(rows),
            'non_test': headroom([r for r in rows if not r['is_test_code']]),
        },
    }


def write_outputs(out_dir: Path, rows, edge_rows, stats) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'labels.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(out_dir / 'runtime_edges.jsonl', 'w', encoding='utf-8') as f:
        for e in edge_rows:
            f.write(json.dumps(e) + '\n')
    (out_dir / 'stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    ap.add_argument('--graph', required=True, type=Path)
    ap.add_argument('--traces', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--no-unwrap', action='store_true',
                    help='label decorated calls with the wrapper, not the __wrapped__ function')
    ap.add_argument('--test-root', action='append', default=[])
    args = ap.parse_args(argv)
    graph = json.loads(args.graph.read_text(encoding='utf-8'))
    headers, records = load_traces(args.traces)
    if not headers:
        ap.error(f'no trace.*.jsonl in {args.traces}')
    roots = tuple(r.removeprefix('./').rstrip('/') for r in args.test_root)
    rows, edge_rows, stats = align(graph, records, unwrap=not args.no_unwrap, test_roots=roots)
    stats['trace_headers'] = headers
    write_outputs(args.out, rows, edge_rows, stats)
    print(json.dumps({k: stats[k] for k in ('observations', 'sites', 'dataset')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
