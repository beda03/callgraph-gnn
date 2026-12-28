"""
Collect many projects with one hard wall-clock budget each; drop what stalls.

    uv run python pipeline/batch.py --work ~/dl_work --jobs 4 [--only funcy,click] [--force]

For every permissively licensed project in ``projects.json``:

  1. clone       blob-less clone, check out the project's ``commit``, else the last
                 one before the pin date
  2. install     fresh Python 3.12 venv per attempt (uv), first attempt whose
                 ``pytest --collect-only`` is clean wins, else the one that
                 collects most tests. Attempts, in order:
                   deps as of the pin date  + requirements file (DyPyBench's)
                   deps as of the pin date
                   latest deps              + requirements file
                   latest deps
                   no install of the project itself (PYTHONPATH=repo) + reqs
  3. collect     pipeline/collect.py (static, traced test run, align)

The whole sequence shares one budget (``--budget``, default 3600 s). Exceeding
it kills the process group and **drops** the project; so does an install that
collects no test, a test run whose pytest exit code is not 0/1, a suite where
fewer than half the tests pass (collection errors count as failures: the
environment is broken, not the project), or no executed site reaching project
code.
Every outcome is appended to ``<work>/data/runs.jsonl`` (the last line per
project wins); ``--force`` re-runs projects that already succeeded.
Logs: ``<work>/logs/<project>.log``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'projects.json'
PYTHON = '3.12'
PYTEST = 'pytest<8'          # the pin date's major; pytest 8 removed nose/`warns(None)`
# setuptools 81 dropped pkg_resources, which old setup.py files and test
# suites import; 80.x still runs on 3.12. Applied to the env and to builds.
SETUPTOOLS = 'setuptools<81'
# below this share of passing tests (collection errors count as failures)
# the environment, not the project, decides what runs: drop
MIN_PASS_RATE = 0.5
# the flags collect.py runs pytest with, so the smoke test sees the same errors
RUN_FLAGS = ['-p', 'no:xdist', '-p', 'no:cacheprovider', '--assert=plain']
EXTRAS = '[test,tests,testing]'
# Exempt from the pin date: build back-ends and pytest itself. Their versions
# from before 2023 do not run on Python 3.12 (setuptools < 68 imports
# pkgutil.ImpImporter); they shape the build, not the project's code.
UNPINNED = ('setuptools', 'setuptools-scm', 'wheel', 'hatchling', 'hatch-vcs', 'hatch-fancy-pypi-readme',
            'flit-core', 'poetry-core', 'pdm-backend', 'cython', 'pytest')
_print_lock = threading.Lock()


class OutOfBudget(Exception):
    pass


class Deadline:
    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def left(self) -> float:
        return self.end - time.monotonic()


def log_line(log: Path, text: str) -> None:
    with open(log, 'a', encoding='utf-8') as f:
        f.write(text.rstrip('\n') + '\n')


def run(cmd: list[str], log: Path, deadline: Deadline, cwd: Path | None = None,
        env: dict | None = None, cap: float | None = None) -> tuple[int, str]:
    """Run in its own process group; kill the whole group when time is up.
    Returns (exit code, combined output). ``cap`` limits this step only (a
    timeout under a cap is a failed step, not a dropped project)."""
    left = deadline.left()
    if left <= 5:
        raise OutOfBudget(cmd[0])
    limit = min(left, cap) if cap else left
    log_line(log, f'$ {shlex.join(cmd)}' + (f'   (cwd={cwd})' if cwd else ''))
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, start_new_session=True, text=True,
                         errors='replace')
    try:
        out, _ = p.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        log_line(log, out or '')
        if cap and limit == cap and deadline.left() > 5:
            log_line(log, f'[batch] step timed out after {cap:.0f}s')
            return 124, out or ''
        raise OutOfBudget(cmd[0])
    log_line(log, out or '')
    return p.returncode, out or ''


# ── pytest output ─────────────────────────────────────────────────────────

_COUNT = re.compile(r'(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)')
_COLLECTED = re.compile(r'(\d+)(?:/\d+)? tests? collected')


def pytest_summary(output: str) -> dict:
    """Counts from pytest's final summary line (``-q`` style)."""
    out: dict[str, int] = {}
    for line in reversed(output.splitlines()):
        if re.search(r'\b(passed|failed|errors?|collected|no tests ran)\b', line) and ' in ' in line:
            for n, k in _COUNT.findall(line):
                out[k.rstrip('s') if k.startswith(('error', 'warning')) else k] = int(n)
            break
    return out


def collected(output: str) -> tuple[int, int]:
    """(tests collected, collection errors) from ``pytest --collect-only -q``."""
    n = sum(int(m) for m in _COLLECTED.findall(output)[-1:])
    if not n and re.search(r'no tests collected', output) is None:
        # -q prints one node id per line and a bare count at the end
        n = sum(1 for line in output.splitlines() if '::' in line)
    err = pytest_summary(output).get('error', 0)
    return n, err


# ── one project ───────────────────────────────────────────────────────────

def clone(p: dict, repo: Path, pin: str, log: Path, dl: Deadline) -> str:
    if not (repo / '.git').exists():
        rc, _ = run(['git', 'clone', '-q', '--filter=blob:none',
                     f"https://github.com/{p['repo']}.git", str(repo)], log, dl)
        if rc:
            raise RuntimeError('clone failed')
    else:
        run(['git', '-C', str(repo), 'checkout', '-q', '-f', '-'], log, dl)  # back to a branch
    rc, head = run(['git', '-C', str(repo), 'rev-parse', '--abbrev-ref', 'origin/HEAD'], log, dl)
    branch = head.strip() if rc == 0 else 'HEAD'
    if p.get('commit'):         # `--before` a bare date depends on the time of day of the run
        rc, sha = 0, p['commit']
    else:
        rc, sha = run(['git', '-C', str(repo), 'rev-list', '-n1', f'--before={pin}', branch], log, dl)
    sha = sha.strip()
    if rc or not sha:
        raise RuntimeError(f'no commit before {pin}')
    rc, _ = run(['git', '-C', str(repo), 'checkout', '-q', '-f', sha], log, dl)
    if rc:
        raise RuntimeError('checkout failed')
    run(['git', '-C', str(repo), 'clean', '-qfdx', '-e', '.venv'], log, dl)
    return sha


def attempts(p: dict, repo: Path, pin: str) -> list[dict]:
    """requirements: 'file' = as written, 'loose' = names only (old pins often
    have no 3.12 wheel and fail to build), None = not installed."""
    req = p.get('requirements')
    has_req = bool(req) and (repo / req).is_file()
    packaged = any((repo / f).is_file() for f in ('setup.py', 'pyproject.toml', 'setup.cfg'))
    reqs = ('file', 'loose') if has_req else ()
    out = []
    if packaged:
        for date in (pin, None):
            for r in ('file', None) if has_req else (None,):
                out.append({'exclude_newer': date, 'requirements': r, 'editable': True})
        if has_req:
            out.append({'exclude_newer': None, 'requirements': 'loose', 'editable': True})
    for r in (*reqs, None):
        out.append({'exclude_newer': None, 'requirements': r, 'editable': False})
    return out


def _req_name(spec: str) -> str | None:
    m = re.match(r'\s*([A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?)', spec)
    return m.group(1) if m else None


def loosen(req: Path, seen: set | None = None) -> list[str]:
    """Requirement names (with extras and markers) without version pins,
    following nested ``-r`` files; editable/URL/constraint lines are skipped."""
    seen = set() if seen is None else seen
    if req in seen or not req.is_file():
        return []
    seen.add(req)
    out: list[str] = []
    for raw in req.read_text(errors='replace').splitlines():
        line = raw.split(' #')[0].strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith(('-r ', '--requirement ')):
            out += loosen(req.parent / line.split(None, 1)[1].strip(), seen)
            continue
        if line.startswith(('-', '.', '/')) or '://' in line:
            continue
        spec, _, marker = line.partition(';')
        name = _req_name(spec)
        if name:
            out.append(name + (f'; {marker.strip()}' if marker.strip() else ''))
    return out


def install(p: dict, repo: Path, a: dict, log: Path, dl: Deadline) -> tuple[bool, str]:
    venv = repo / '.venv'
    py = str(venv / 'bin' / 'python')
    rc, _ = run(['uv', 'venv', '-q', '--clear', '-p', PYTHON, str(venv)], log, dl)
    if rc:
        return False, py
    constraints = log.with_suffix('.build-constraints.txt')
    constraints.write_text(SETUPTOOLS + '\n')
    cmd = ['uv', 'pip', 'install', '-q', '--python', py, PYTEST, SETUPTOOLS,
           '--build-constraints', str(constraints)]
    if a['exclude_newer']:
        cmd += ['--exclude-newer', a['exclude_newer']]
        today = time.strftime('%Y-%m-%d')
        extra_names = [n for r in p.get('extra_requirements', []) if (n := _req_name(r))]
        for pkg in (*UNPINNED, *extra_names):      # extras are deliberate fixes
            cmd += ['--exclude-newer-package', f'{pkg}={today}']
    if a['editable']:
        cmd += ['-e', f'.{EXTRAS}']
    if a['requirements'] == 'file':
        cmd += ['-r', p['requirements']]
    elif a['requirements'] == 'loose':
        loose = log.with_suffix('.loose-requirements.txt')
        loose.write_text('\n'.join(loosen(repo / p['requirements'])) + '\n')
        cmd += ['-r', str(loose)]
    cmd += p.get('extra_requirements', [])        # documented per-project fixes
    rc, _ = run(cmd, log, dl, cwd=repo, cap=1200)
    return rc == 0, py


def test_env(repo: Path, a: dict) -> dict:
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    env.pop('VIRTUAL_ENV', None)
    if not a['editable']:
        env['PYTHONPATH'] = str(repo)
    return env


def try_collect(py: str, p: dict, repo: Path, a: dict, log: Path, dl: Deadline) -> tuple[int, int, list[str]]:
    base = [py, '-m', 'pytest', '--collect-only', '-q', *RUN_FLAGS,
            '--continue-on-collection-errors', p['test_path']]
    for extra in ([], ['-o', 'addopts=']):          # addopts may need plugins we lack
        rc, out = run(base + extra, log, dl, cwd=repo, env=test_env(repo, a), cap=600)
        if rc != 4:                                  # 4 = usage error
            n, err = collected(out)
            return n, err, extra
    return 0, 0, []


def process(p: dict, work: Path, budget: float, pin: str) -> dict:
    name = p['name']
    repo, out = work / 'repos' / name, work / 'data' / name
    log = work / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('')
    dl = Deadline(budget)
    t0 = time.monotonic()
    rec: dict = {'project': name, 'repo': p['repo'], 'license': p['license'],
                 'started': time.strftime('%Y-%m-%dT%H:%M:%S')}

    def done(status: str, **kw) -> dict:
        rec.update(status=status, seconds=round(time.monotonic() - t0), **kw)
        return rec

    try:
        rec['commit'] = clone(p, repo, pin, log, dl)
        rec['commit_date'] = subprocess.run(
            ['git', '-C', str(repo), 'log', '-1', '--format=%cs'],
            capture_output=True, text=True).stdout.strip()

        best = None
        tried = []
        for a in attempts(p, repo, pin):
            ok, py = install(p, repo, a, log, dl)
            if not ok:
                tried.append({**a, 'result': 'install failed'})
                continue
            n, err, extra = try_collect(py, p, repo, a, log, dl)
            tried.append({**a, 'collected': n, 'collection_errors': err})
            if n and (best is None or (n, -err) > (best[1], -best[2])):
                best = (a, n, err, extra)
            if n and not err:
                break
        rec['install_attempts'] = tried
        if best is None:
            return done('dropped', stage='install', reason='no attempt collected any test')
        a, n, err, extra = best
        if tried[-1].get('collected') != n or tried[-1].get('collection_errors') != err:
            ok, py = install(p, repo, a, log, dl)      # re-create the best env
            if not ok:
                return done('dropped', stage='install', reason='best attempt did not reinstall')
        rec['install'] = {**a, 'collected': n, 'collection_errors': err,
                          'pytest_extra': extra}

        py = str(repo / '.venv' / 'bin' / 'python')
        pytest_args = [p['test_path'], '--continue-on-collection-errors', *extra]
        cmd = [sys.executable, str(HERE / 'collect.py'), '--project', str(repo),
               '--out', str(out), '--python', py,
               '--pytest-args', shlex.join(pytest_args)]
        if (repo / p['test_path']).is_dir():
            cmd += ['--test-root', p['test_path']]
        rc, output = run(cmd, log, dl, env=test_env(repo, a))
        rec['pytest'] = pytest_summary(output)
        stats_file = out / 'stats.json'
        if rc or not stats_file.is_file():
            return done('dropped', stage='collect', reason=f'collect.py exit {rc}')
        stats = json.loads(stats_file.read_text())
        rec['ltb'] = stats.get('ltb')
        prc = stats.get('pytest_exit_code')
        rec['pytest_exit_code'] = prc
        if prc not in (0, 1):
            return done('dropped', stage='tests', reason=f'pytest exit {prc}')
        h = stats['headroom']
        pt = rec['pytest']
        ran = pt.get('passed', 0) + pt.get('failed', 0) + pt.get('error', 0)
        rec['pass_rate'] = round(pt.get('passed', 0) / ran, 4) if ran else None
        if not ran or pt.get('passed', 0) < MIN_PASS_RATE * ran:
            return done('dropped', stage='tests',
                        reason=f"suite largely broken here: {pt.get('passed', 0)}/{ran} passed")
        if not h['all']['sites_into_project']:
            return done('dropped', stage='labels', reason='no executed site reached project code')
        rec['summary'] = {
            'sites': stats['sites']['total'], 'executed': stats['sites']['executed'],
            'dataset_rows': stats['dataset']['rows'],
            'P': h['all']['sites_into_project'], 'P_src': h['non_test']['sites_into_project'],
            'recall': h['all']['site_recall'], 'recall_src': h['non_test']['site_recall'],
            'precision': stats['ltb_resolved_precision']['precision'],
            'project_callee_alignment': stats['observations']['project_callee_alignment_rate'],
        }
        return done('ok')
    except OutOfBudget:
        return done('dropped', stage='budget', reason=f'exceeded {budget:.0f}s')
    except Exception as e:  # noqa: BLE001 - any failure drops the project, recorded
        return done('dropped', stage='error', reason=f'{type(e).__name__}: {e}')


def latest_runs(path: Path) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                runs[r['project']] = r
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='holds repos/, data/, logs/')
    ap.add_argument('--manifest', type=Path, default=MANIFEST)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--budget', type=float, default=3600, help='seconds per project, all steps')
    ap.add_argument('--only', default='', help='comma-separated project names')
    ap.add_argument('--force', action='store_true', help='re-run projects already ok')
    args = ap.parse_args(argv)

    man = json.loads(args.manifest.read_text())
    pin = man['pin']['before']
    work = args.work.resolve()
    (work / 'data').mkdir(parents=True, exist_ok=True)
    runs_file = work / 'data' / 'runs.jsonl'
    prev = latest_runs(runs_file)
    only = {s for s in args.only.split(',') if s}

    todo = []
    for p in man['projects']:
        if only and p['name'] not in only:
            continue
        if not p['permissive']:
            if p['name'] not in prev:
                with open(runs_file, 'a') as f:
                    f.write(json.dumps({'project': p['name'], 'repo': p['repo'],
                                        'license': p['license'], 'status': 'excluded',
                                        'reason': p['excluded']}) + '\n')
            continue
        if not args.force and prev.get(p['name'], {}).get('status') == 'ok':
            continue
        todo.append(p)
    print(f'[batch] {len(todo)} projects, {args.jobs} at a time, {args.budget:.0f}s each')

    def one(p):
        r = process(p, work, args.budget, pin)
        with _print_lock:
            with open(runs_file, 'a') as f:
                f.write(json.dumps(r) + '\n')
            s = r.get('summary', {})
            extra = (f"rows={s['dataset_rows']} P_src={s['P_src']} recall_src={s['recall_src']}"
                     if s else f"{r.get('stage')}: {r.get('reason')}")
            print(f"[batch] {r['status']:8} {r['project']:24} {r['seconds']:5}s  {extra}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(one, todo))
    final = latest_runs(runs_file)
    c: dict[str, int] = {}
    for r in final.values():
        c[r['status']] = c.get(r['status'], 0) + 1
    print(f'[batch] this run: {sum(r["status"] == "ok" for r in results)}/{len(results)} ok; '
          f'all runs: {c}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
