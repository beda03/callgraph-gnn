"""
PyCG 1.0.0 on every dataset project, and its answer per LTB call site.

    python pipeline/pycg_run.py --work ~/dl_work --name step1-pycg

PyCG gets the Python files LTB saw. Package root = ``src`` in src-layout
projects (their tests are then outside it), else the repository root. It only
parses; nothing in the project is run or written. Output, in the run
directory: ``<project>.json`` (PyCG's document) and ``projects.jsonl`` (root,
time, modules it could not parse).

``site_targets`` joins a document to the LTB graph: calls by exact position,
definitions by file, ``def`` line and name. Calls without a call expression of
their own (``implicit``: for, with, decorators, properties ...) are left out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import runs
from dataset import ok_projects

CALLABLE = ('FUNCTION', 'METHOD', 'CONSTRUCTOR')
Position = tuple[str, int, int, int, int]


def position(site: dict) -> Position:
    return (site['path'], site['line'], site['col'], site['end_line'], site['end_col'])


def package_root(files: list[str]) -> str:
    """'src' for the src layout, '' (the repository root) otherwise."""
    src_layout = any(f.startswith('src/') for f in files) and 'src/__init__.py' not in files
    return 'src' if src_layout else ''


def run_project(repo: Path, graph: dict, out: Path) -> dict:
    files = sorted(n['path'] for n in graph['nodes'] if n['type'] == 'FILE' and n['language'] == 'python')
    root = package_root(files)
    entry = [str(repo / f) for f in files if not root or f.startswith(root + '/')]
    # -I: the analysed project must not shadow the modules PyCG imports
    cmd = [sys.executable, '-I', '-m', 'pycg', '--package', str(repo / root), '-o', str(out), *entry]
    start = time.monotonic()
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f'pycg exited {proc.returncode} on {repo}:\n{proc.stdout[-3000:]}')
    modules = json.loads(out.read_text(encoding='utf-8'))['modules']
    return {'root': root, 'files': len(entry), 'seconds': round(time.monotonic() - start, 1),
            'failed_modules': {k: m['cause'] for k, m in modules.items() if m.get('cause')}}


def site_targets(doc: dict, root: str, graph: dict) -> dict[Position, dict]:
    """Position → ``{'targets': node ids, 'status': ...}`` for every call PyCG reports.

    status: ``project`` (>= 1 target is a project function of the graph),
    ``outside`` (it answers, but with no such function), ``unresolved``.
    """
    node_at = {(n['path'], n['line_start'], n['name']): n['id'] for n in graph['nodes']
               if n['type'] in CALLABLE and n['language'] == 'python'}
    prefix = root + '/' if root else ''
    path_of = {name: prefix + m['file'] for name, m in doc['modules'].items()}
    definitions = doc['definitions']

    def node(name: str) -> str | None:
        d = definitions.get(name)
        if d is None or d['kind'] != 'function':
            return None
        return node_at.get((path_of[d['module']], d['lines'][0], name.rsplit('.', 1)[-1]))

    out: dict[Position, dict] = {}
    for caller, calls in doc['calls'].items():
        for c in calls:
            if 'implicit' in c:
                continue
            path = path_of[c.get('module') or definitions[caller]['module']]
            at = out.setdefault((path, c['line'], c['col'], *c['end']), {'targets': set(), 'status': 'unresolved'})
            at['targets'] |= {i for i in map(node, c['callees']) if i}
            if at['targets']:
                at['status'] = 'project'
            elif c['callees']:
                at['status'] = 'outside'
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='batch.py work directory')
    ap.add_argument('--name', default='step1-pycg')
    args = ap.parse_args(argv)
    work = args.work.expanduser()
    names = ok_projects(work / 'data')
    out = runs.create(work, args.name, {'cap': 'default (5000)', 'projects': len(names)})
    with open(out / 'projects.jsonl', 'w', encoding='utf-8') as f:
        for n in names:
            graph = json.loads((work / 'data' / n / 'graph.json').read_text(encoding='utf-8'))
            r = {'project': n, **run_project(work / 'repos' / n, graph, out / f'{n}.json')}
            f.write(json.dumps(r) + '\n')
            print(json.dumps(r))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
