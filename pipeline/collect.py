"""
Build the labelled call-site data for one project, end to end.

    python pipeline/collect.py --project /path/to/proj --out data/proj \\
        [--python /path/to/proj/.venv/bin/python] [--pytest-args "-x tests"]

Steps
  1. static   LTB graph with call sites          → <out>/graph.json
  2. dynamic  project test suite under ltb_trace → <out>/traces/trace.<pid>.jsonl
  3. align    labels + runtime edges + stats     → <out>/{labels,runtime_edges}.jsonl, stats.json

LTB runs as an external command (``pipeline/ltb.py``). The test suite runs
in the *project's* interpreter (``--python``, ≥3.11, 3.12+ recommended for
the exact ``sys.monitoring`` backend); the tracer is injected through
PYTHONPATH, so nothing is installed into the project's environment.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ltb  # noqa: E402
from align import align, load_traces, write_outputs  # noqa: E402

# pytest exit codes that still mean "the suite ran": ok, some tests failed.
_PYTEST_RAN = {0, 1}


def run_static(project: Path, out: Path) -> dict:
    graph = ltb.analyze(project, out / 'graph.json')
    m = graph['metadata']
    print(f"[static]  {m['call_sites']} call sites "
          f"({m['calls_resolved']} resolved, {m['calls_external']} external, "
          f"{m['calls_dynamic']} dynamic)")
    return graph


def run_dynamic(project: Path, out: Path, python: str, pytest_args: list[str],
                backend: str | None, timeout: int | None) -> int:
    traces = out / 'traces'
    if traces.exists():
        shutil.rmtree(traces)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        p for p in (str(HERE / 'tracer'), env.get('PYTHONPATH')) if p)
    env['LTB_TRACE_ROOT'] = str(project)
    env['LTB_TRACE_OUT'] = str(traces)
    if backend:
        env['LTB_TRACE_BACKEND'] = backend
    # xdist workers would each need the plugin; one process keeps it simple.
    cmd = [python, '-m', 'pytest', '-p', 'ltb_trace', '-p', 'no:xdist',
           '-p', 'no:cacheprovider', '-q',
           # pytest's assert rewriting re-positions calls inside `assert` (pytest<8
           # gives them the statement's span), which breaks exact site alignment.
           '--assert=plain', *pytest_args]
    print(f"[dynamic] {' '.join(shlex.quote(c) for c in cmd)}  (cwd={project})")
    proc = subprocess.run(cmd, cwd=project, env=env, timeout=timeout)
    if proc.returncode not in _PYTEST_RAN:
        print(f"[dynamic] pytest exited with {proc.returncode} — traces may be incomplete")
    return proc.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Collect static + runtime call data for one project.')
    ap.add_argument('--project', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--python', default=sys.executable,
                    help="interpreter of the project's environment (default: this one)")
    ap.add_argument('--pytest-args', default='', help='extra pytest arguments, one string')
    ap.add_argument('--backend', choices=('monitoring', 'setprofile'))
    ap.add_argument('--timeout', type=int, default=None, help='seconds for the test run')
    ap.add_argument('--skip-tests', action='store_true', help='reuse existing <out>/traces')
    ap.add_argument('--no-unwrap', action='store_true')
    ap.add_argument('--test-root', action='append', default=[],
                    help='project-relative dir/file that is test code (repeatable), '
                         'on top of the pytest naming conventions')
    args = ap.parse_args(argv)

    project = args.project.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    graph = run_static(project, out)
    rc = None
    if not args.skip_tests:
        rc = run_dynamic(project, out, args.python, shlex.split(args.pytest_args),
                         args.backend, args.timeout)

    headers, records = load_traces(out / 'traces')
    if not headers:
        print('[align]   no traces found — did the test run start?')
        return 1
    roots = tuple(r.removeprefix('./').rstrip('/') for r in args.test_root)
    rows, edge_rows, stats = align(graph, records, unwrap=not args.no_unwrap, test_roots=roots)
    stats['project'] = project.name
    stats['ltb'] = ltb.provenance()
    stats['test_roots'] = list(roots)
    stats['pytest_exit_code'] = rc
    stats['trace_headers'] = headers
    write_outputs(out, rows, edge_rows, stats)

    o, d = stats['observations'], stats['dataset']
    print(f"[align]   {o['aligned_to_site']}/{o['total']} observations aligned "
          f"({o['alignment_rate']:.1%}); project-callee alignment "
          f"{o['project_callee_alignment_rate']}; {stats['sites']['executed']} sites executed")
    print(f"[dataset] {d['rows']} labelled unresolved sites "
          f"({d['polymorphic_rows']} polymorphic) → {out / 'labels.jsonl'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
