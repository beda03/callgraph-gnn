"""Runtime tracer (pipeline/tracer/ltb_trace.py) + aligner (pipeline/align.py).

The tracer runs in a subprocess, as it does for real projects: once with the
interpreter running these tests, and once with a Python 3.12+ if one is on
PATH (the exact `sys.monitoring` backend).
"""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import ltb  # noqa: E402  # pyright: ignore[reportMissingImports]
from align import align, load_traces  # noqa: E402  # pyright: ignore[reportMissingImports]

CORE = textwrap.dedent('''\
    import functools


    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kw):
            return fn(*args, **kw)
        return wrapper


    class Base:
        def step(self, x):
            return x

        def run(self, x):
            return self.step(x)


    class Child(Base):
        def __init__(self):
            self.v = 1

        def step(self, x):
            return super().step(x) + 1


    @deco
    def apply(items):
        handlers = [Child().step, Base().step]
        out = [handlers[i % 2](i) for i in items]
        out.append(getattr(Child(), "step")(2))
        out.append(sorted([3, 1], key=Base().step))
        for obj in (Base(), Child()):
            out.append(obj.run(1))
        return out
''')

DRIVER = textwrap.dedent('''\
    import sys
    sys.path.insert(0, {tracer!r})
    sys.path.insert(0, {project!r})
    import ltb_trace
    with ltb_trace.Tracer({project!r}, {out!r}, backend={backend!r}):
        from pkg import core
        core.apply([0, 1])
''')


def _find_py312() -> str | None:
    if sys.version_info >= (3, 12):
        return sys.executable
    for name in ('python3.14', 'python3.13', 'python3.12'):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def _collect(tmp_path: Path, python: str, backend: str):
    project = tmp_path / 'proj'
    (project / 'pkg').mkdir(parents=True)
    (project / 'pkg' / '__init__.py').write_text('')
    (project / 'pkg' / 'core.py').write_text(CORE)
    out = tmp_path / 'traces'
    script = DRIVER.format(tracer=str(ROOT / 'pipeline' / 'tracer'),
                           project=str(project), out=str(out), backend=backend)
    subprocess.run([python, '-I', '-c', script], check=True, cwd=tmp_path)
    graph = ltb.analyze(project, tmp_path / 'graph.json')
    headers, records = load_traces(out)
    assert headers and headers[0]['backend'] == backend
    rows, edges, stats = align(graph, records)
    return graph, headers, rows, edges, stats


def _row(rows, text):
    matches = [r for r in rows if r['text'] == text]
    assert len(matches) == 1, (text, [r['text'] for r in rows])
    return matches[0]


def _qn(row):
    return set(row['runtime_callee_qualnames'])


BACKENDS = []
if sys.version_info >= (3, 11):
    BACKENDS.append(pytest.param((sys.executable, 'setprofile'), id='setprofile'))
if _find_py312():
    BACKENDS.append(pytest.param((_find_py312(), 'monitoring'), id='monitoring'))


@pytest.fixture(params=BACKENDS)
def collected(request, tmp_path):
    python, backend = request.param
    return (backend, *_collect(tmp_path, python, backend))


def test_unresolved_sites_get_runtime_labels(collected):
    backend, graph, headers, rows, edges, stats = collected
    dyn = _row(rows, 'handlers[i % 2](i)')
    assert dyn['ltb_status'] == 'dynamic' and dyn['dataset_row']
    assert _qn(dyn) == {'Child.step', 'Base.step'}          # polymorphic set
    assert stats['dataset']['polymorphic_rows'] >= 1

    assert _qn(_row(rows, 'getattr(Child(), "step")(2)')) == {'Child.step'}
    sup = _row(rows, 'super().step(x)')
    assert sup['callee_kind'] == 'super' and _qn(sup) == {'Base.step'}


def test_ltb_precision_is_measured_against_dynamic_dispatch(collected):
    *_, rows, edges, stats = collected
    row = _row(rows, 'self.step(x)')
    # LTB binds self.step to Base.step; at runtime Child overrides it.
    assert row['ltb_status'] == 'resolved'
    assert _qn(row) == {'Base.step', 'Child.step'}
    assert row['ltb_correct'] is True                        # its target is among them
    assert stats['ltb_resolved_precision']['checked'] >= 1


def test_callback_entered_from_c_is_not_attributed_to_a_site(collected):
    backend, graph, headers, rows, *_ = collected
    for r in rows:
        if r['text'].startswith('sorted('):
            assert r['runtime_callees'] == []
    if backend == 'setprofile':
        assert headers[0]['diagnostics'].get('__via_c__', 0) >= 1


def test_only_decorator_application_is_lost(collected):
    *_, stats = collected
    lost = stats['observations']['lost_project_call_examples']
    assert [x['callee'][2] for x in lost] == ['deco']        # `@deco` has no call site
    assert stats['observations']['dropped']['caller_file_not_in_graph'] == 0


def test_runtime_edges_use_node_ids(collected):
    backend, graph, headers, rows, edges, stats = collected
    ids = {n['id'] for n in graph['nodes']}
    assert edges and all(e['source'] in ids and e['target'] in ids for e in edges)


@pytest.mark.skipif(_find_py312() is None, reason='needs Python 3.12+ for sys.monitoring')
def test_monitoring_resolves_classes_and_decorators(tmp_path):
    python = _find_py312()
    assert python
    graph, headers, rows, edges, stats = _collect(tmp_path, python, 'monitoring')
    # Child() → the __init__ the MRO picks; Base() has only object.__init__.
    child_inits = [r for r in rows if r['text'] == 'Child()']
    assert child_inits and all(_qn(r) == {'Child.__init__'} for r in child_inits)
    base_inits = [r for r in rows if r['text'] == 'Base()']
    assert base_inits and all(r['label_kind'] == 'library' for r in base_inits)
    # ...but the instantiated class itself is recorded, so a static edge to
    # the CLASS node can be credited.
    base_id = next(n['id'] for n in graph['nodes'] if n.get('qualname') == 'Base')
    assert all(r['instantiated_classes'] == [base_id] for r in base_inits)
    # wrapper → fn(...) is labelled with the decorated function itself
    fwd = _row(rows, 'fn(*args, **kw)')
    assert _qn(fwd) == {'apply'}


def test_setprofile_tracer_rearms_after_code_under_test_clears_it(tmp_path):
    script = textwrap.dedent(f'''\
        import sys
        sys.path.insert(0, {str(ROOT / 'pipeline' / 'tracer')!r})
        import ltb_trace
        t = ltb_trace.Tracer({str(tmp_path)!r}, {str(tmp_path / 'out')!r}, backend='setprofile').start()
        t.rearm()                                  # intact → no-op
        sys.setprofile(None)                       # a test kills the hook
        t.rearm(); t.rearm()
        print(t.counts[('__profile_rearmed__',)], sys.getprofile() is t._hook)
        t.stop()
    ''')
    out = subprocess.run([sys.executable, '-I', '-c', script], check=True,
                         capture_output=True, text=True).stdout.split()
    assert out == ['1', 'True']
