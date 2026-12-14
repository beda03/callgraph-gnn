"""
ltb_trace — runtime call tracer: the *dynamic* half of the call-graph-completion
dataset. Dependency-free on purpose: it runs inside the analysed project's own
interpreter, not LTB's.

For every call made *from* project code it records

    caller code   (path, qualname, firstlineno)
    call position (line, end_line, col, end_col)   — co_positions() of the CALL
    callee        a project/outside Python function, or a C callable

aggregated with a count, and writes one JSON Lines file per process.

Backends
--------
``monitoring`` (Python 3.12+, default there) — ``sys.monitoring`` CALL events
    hand over the *callable object itself* at the call instruction, so the
    label is exact: a class call is attributed to the ``__init__`` the MRO
    actually picks, a bound method to its function, a ``functools.partial`` to
    its ``func``, a decorated function to the wrapper *and* (``unwrapped``) to
    the function under ``__wrapped__``. Callbacks invoked from C code
    (``sorted(key=f)``) produce no CALL event at the C call's site, so they
    can never be mislabelled.

``setprofile`` (3.11 fallback) — ``sys.setprofile`` ``call`` events. The
    callee is the entered frame; the site is the caller frame's CALL
    instruction. Calls entered through a builtin *function* are dropped
    (``c_call`` guard), but a callback entered through a C *type*
    (``list(map(f, xs))``) cannot be told apart and is attributed to that
    site. Records carry ``"backend": "setprofile"`` so the aligner can report
    them separately.

Use
---
As a pytest plugin (the normal case)::

    PYTHONPATH=/path/to/callgraph-gnn/pipeline/tracer \\
    LTB_TRACE_ROOT=/path/to/project LTB_TRACE_OUT=/tmp/traces \\
    python -m pytest -p ltb_trace

Programmatically::

    with Tracer(root, out_dir):
        run_something()

Environment: ``LTB_TRACE_ROOT`` (default: pytest rootdir / cwd),
``LTB_TRACE_OUT`` (default: ``<root>/.ltb_trace``), ``LTB_TRACE_BACKEND``
(``monitoring`` | ``setprofile``; default: best available).
"""

from __future__ import annotations

import dis
import functools
import json
import os
import sys
import threading
import types
from collections import Counter
from typing import Any

__all__ = ['Tracer', 'start', 'stop']

FORMAT_VERSION = 1

# Directory names that mark third-party / generated code even when it lives
# under the project root (an in-tree virtualenv, a tox env, a build dir).
_FOREIGN_DIRS = {
    'site-packages', 'dist-packages', '.venv', 'venv', '.tox', '.nox',
    'node_modules', '__pycache__', 'build', 'dist', '.eggs',
}

_CALL_OPS = {dis.opmap[n] for n in ('CALL', 'CALL_FUNCTION_EX', 'CALL_KW')
             if n in dis.opmap}

# sys.monitoring exists from 3.12; typed loosely so 3.11 type-checks too.
_MON: Any = getattr(sys, 'monitoring', None)

_CACHE_OP = dis.opmap.get('CACHE', 0)

_TOOL_NAME = 'ltb_trace'


def _opcode_at(code_bytes: bytes, lasti: int) -> int:
    """Opcode of the instruction owning byte offset ``lasti``. On 3.11 a
    profiled caller's ``f_lasti`` sits on the CALL's trailing inline CACHE
    entries, not on the CALL itself — walk back over them."""
    i = lasti
    while i > 0 and code_bytes[i] == _CACHE_OP:
        i -= 2
    return code_bytes[i]


class Tracer:
    """Record calls made from code under ``root``; see module docstring."""

    def __init__(self, root: str, out_dir: str, backend: str | None = None):
        self.root = os.path.realpath(root)
        self.out_dir = out_dir
        if backend is None:
            backend = 'monitoring' if _MON is not None else 'setprofile'
        if backend == 'monitoring' and not _MON is not None:
            raise RuntimeError('sys.monitoring needs Python 3.12+')
        if sys.version_info < (3, 11):
            raise RuntimeError('ltb_trace needs Python 3.11+ (co_positions, co_qualname)')
        self.backend = backend
        self.counts: Counter = Counter()
        self._relpath_cache: dict[str, str | None] = {}
        self._positions_cache: dict[types.CodeType, list] = {}
        self._tool_id: int | None = None
        self._c_depth = threading.local()
        self._running = False
        # One bound-method object, so `sys.getprofile() is self._hook` holds.
        self._hook = self._profile

    # ── path / code helpers ─────────────────────────────────────────────

    def _relpath(self, filename: str) -> str | None:
        """Project-relative POSIX path, or None for code outside the project."""
        try:
            return self._relpath_cache[filename]
        except KeyError:
            pass
        rel = None
        if filename and not filename.startswith('<'):
            real = os.path.realpath(filename)
            if real == self.root or real.startswith(self.root + os.sep):
                rel = os.path.relpath(real, self.root).replace(os.sep, '/')
                if any(p in _FOREIGN_DIRS for p in rel.split('/')[:-1]):
                    rel = None
        self._relpath_cache[filename] = rel
        return rel

    def _position(self, code: types.CodeType, offset: int):
        positions = self._positions_cache.get(code)
        if positions is None:
            positions = list(code.co_positions())
            self._positions_cache[code] = positions
        idx = offset // 2
        return positions[idx] if 0 <= idx < len(positions) else (None,) * 4

    def _code_ref(self, code: types.CodeType) -> tuple:
        rel = self._relpath(code.co_filename)
        if rel is not None:
            return ('py', rel, code.co_qualname, code.co_firstlineno)
        # Outside the project: keep just enough to say *what* it was.
        return ('outside', _short_origin(code.co_filename), code.co_qualname, None)

    # ── callee description (monitoring backend) ────────────────────────

    def _callees(self, obj) -> list[tuple[str, tuple, tuple | None]]:
        """[(role, callee_ref, unwrapped_ref)] for a callable about to be called.

        role: direct | init | new | metacall | partial | call (``__call__``).
        """
        role = 'direct'
        for _ in range(8):                     # peel partials / bound methods
            if isinstance(obj, functools.partial):
                obj, role = obj.func, 'partial'
            elif isinstance(obj, types.MethodType):
                obj = obj.__func__
            elif isinstance(obj, (staticmethod, classmethod)):
                obj = obj.__func__
            else:
                break

        if isinstance(obj, types.FunctionType):
            return [(role, self._code_ref(obj.__code__), self._unwrapped(obj))]

        if isinstance(obj, type):
            out = []
            meta_call = _mro_lookup(type(obj), '__call__')
            if isinstance(meta_call, types.FunctionType):
                out.append(('metacall', self._code_ref(meta_call.__code__), None))
            new = _mro_lookup(obj, '__new__')
            if isinstance(new, staticmethod):
                new = new.__func__
            if isinstance(new, types.FunctionType):
                out.append(('new', self._code_ref(new.__code__), None))
            init = _mro_lookup(obj, '__init__')
            if isinstance(init, types.FunctionType):
                out.append(('init', self._code_ref(init.__code__), self._unwrapped(init)))
            if not out:
                out.append(('init', ('c', _c_name(obj), None, None), None))
            return out

        call = _mro_lookup(type(obj), '__call__')
        if isinstance(call, types.FunctionType):
            return [('call', self._code_ref(call.__code__), None)]
        return [(role, ('c', _c_name(obj), None, None), None)]

    def _class_ref(self, cls) -> tuple | None:
        """('class', path, qualname) for a project class, else None. Lets the
        aligner credit a static edge to the *class* at an instantiation site,
        whose runtime callee is whichever ``__init__`` the MRO picked."""
        module = sys.modules.get(getattr(cls, '__module__', '') or '')
        filename = getattr(module, '__file__', None)
        rel = self._relpath(filename) if filename else None
        return ('class', rel, cls.__qualname__) if rel else None

    def _unwrapped(self, fn) -> tuple | None:
        inner, seen = fn, 0
        while hasattr(inner, '__wrapped__') and seen < 10:
            inner, seen = inner.__wrapped__, seen + 1
        if inner is fn:
            return None
        while isinstance(inner, types.MethodType):
            inner = inner.__func__
        if isinstance(inner, types.FunctionType):
            return self._code_ref(inner.__code__)
        return None

    # ── monitoring backend ──────────────────────────────────────────────

    def _on_call(self, code, offset, callable_obj, arg0):
        caller_rel = self._relpath(code.co_filename)
        if caller_rel is None:
            return _MON.DISABLE      # never fires here again
        try:
            pos = self._position(code, offset)
            caller = (caller_rel, code.co_qualname, code.co_firstlineno)
            cls_ref = (self._class_ref(callable_obj)
                       if isinstance(callable_obj, type) else None)
            for role, callee, unwrapped in self._callees(callable_obj):
                self.counts[(caller, tuple(pos), role, callee, unwrapped, cls_ref)] += 1
        except Exception:                      # a tracer must never break the run
            self.counts[('__error__',)] += 1

    # ── setprofile backend ──────────────────────────────────────────────

    def _profile(self, frame, event, arg):
        if event == 'c_call':
            d = self._c_depth.__dict__.setdefault('frames', {})
            d[id(frame)] = d.get(id(frame), 0) + 1
            return
        if event in ('c_return', 'c_exception'):
            d = self._c_depth.__dict__.setdefault('frames', {})
            if d.get(id(frame)):
                d[id(frame)] -= 1
            return
        if event != 'call':
            return
        caller_frame = frame.f_back
        if caller_frame is None:
            return
        ccode = caller_frame.f_code
        caller_rel = self._relpath(ccode.co_filename)
        if caller_rel is None:
            return
        try:
            d = self._c_depth.__dict__.get('frames', {})
            if d.get(id(caller_frame)):
                self.counts[('__via_c__',)] += 1      # entered from a C function
                return
            lasti = caller_frame.f_lasti
            if _opcode_at(ccode.co_code, lasti) not in _CALL_OPS:
                # generator resume, property getter, operator dunder, ...
                self.counts[('__non_call__',)] += 1
                return
            pos = self._position(ccode, lasti)
            caller = (caller_rel, ccode.co_qualname, ccode.co_firstlineno)
            callee = self._code_ref(frame.f_code)
            self.counts[(caller, tuple(pos), 'unknown', callee, None, None)] += 1
        except Exception:
            self.counts[('__error__',)] += 1

    # ── lifecycle ───────────────────────────────────────────────────────

    def start(self) -> 'Tracer':
        if self._running:
            return self
        if self.backend == 'monitoring':
            mon = _MON
            for tool_id in (mon.PROFILER_ID, 3, 4, 1):
                if mon.get_tool(tool_id) is None:
                    self._tool_id = tool_id
                    break
            if self._tool_id is None:
                raise RuntimeError('no free sys.monitoring tool id')
            mon.use_tool_id(self._tool_id, _TOOL_NAME)
            mon.register_callback(self._tool_id, mon.events.CALL, self._on_call)
            mon.set_events(self._tool_id, mon.events.CALL)
        else:
            sys.setprofile(self._hook)
            threading.setprofile(self._hook)
        self._running = True
        return self

    def rearm(self) -> None:
        """Re-install the profile hook if code under test replaced it.

        Only the setprofile backend can be knocked out this way (a test that
        calls ``sys.setprofile(None)`` silently ends tracing for the rest of
        the session); ``sys.monitoring`` tools do not interfere. The count is
        reported in the header so a truncated trace is never mistaken for a
        complete one.
        """
        if not self._running or self.backend != 'setprofile':
            return
        if sys.getprofile() is not self._hook:
            self.counts[('__profile_rearmed__',)] += 1
            sys.setprofile(self._hook)
            threading.setprofile(self._hook)

    def stop(self) -> str | None:
        """Stop tracing and write the trace file; returns its path."""
        if not self._running:
            return None
        if self.backend == 'monitoring':
            mon = _MON
            mon.set_events(self._tool_id, 0)
            mon.register_callback(self._tool_id, mon.events.CALL, None)
            mon.free_tool_id(self._tool_id)
        else:
            if sys.getprofile() is not self._hook:
                self.counts[('__profile_lost_at_stop__',)] += 1
            sys.setprofile(None)
            threading.setprofile(None)  # type: ignore[arg-type]
        self._running = False
        return self.dump()

    def dump(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f'trace.{os.getpid()}.jsonl')
        diag = {k[0]: v for k, v in self.counts.items() if len(k) == 1}
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'header': {
                'format': FORMAT_VERSION,
                'backend': self.backend,
                'python': '.'.join(map(str, sys.version_info[:3])),
                'root': self.root,
                'diagnostics': diag,
            }}) + '\n')
            for key, n in self.counts.items():
                if len(key) == 1:
                    continue
                caller, pos, role, callee, unwrapped, cls_ref = key
                f.write(json.dumps({
                    'caller': list(caller),
                    'pos': list(pos),
                    'role': role,
                    'callee': list(callee),
                    'unwrapped': list(unwrapped) if unwrapped else None,
                    # the project class being instantiated (`Cls()` sites)
                    'cls': list(cls_ref) if cls_ref else None,
                    'count': n,
                }) + '\n')
        return path

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def _mro_lookup(cls, name):
    for klass in getattr(cls, '__mro__', ()):
        if name in vars(klass):
            return vars(klass)[name]
    return None


def _c_name(obj) -> str:
    mod = getattr(obj, '__module__', None) or type(obj).__module__
    name = getattr(obj, '__qualname__', None) or type(obj).__qualname__
    return f'{mod}.{name}' if mod else name


def _short_origin(filename: str) -> str:
    """`.../site-packages/requests/api.py` → `requests/api.py`."""
    parts = filename.replace(os.sep, '/').split('/')
    for marker in ('site-packages', 'dist-packages'):
        if marker in parts:
            return '/'.join(parts[parts.index(marker) + 1:])
    return '/'.join(parts[-2:])


# ── module-level convenience + pytest plugin hooks ─────────────────────────

_active: Tracer | None = None


def start(root: str | None = None, out_dir: str | None = None,
          backend: str | None = None) -> Tracer:
    global _active
    root = root or os.environ.get('LTB_TRACE_ROOT') or os.getcwd()
    out_dir = out_dir or os.environ.get('LTB_TRACE_OUT') or os.path.join(root, '.ltb_trace')
    backend = backend or os.environ.get('LTB_TRACE_BACKEND') or None
    _active = Tracer(root, out_dir, backend).start()
    return _active


def stop() -> str | None:
    global _active
    path = _active.stop() if _active else None
    _active = None
    return path


def pytest_configure(config):
    start(root=os.environ.get('LTB_TRACE_ROOT') or str(config.rootpath))


def pytest_runtest_setup(item):
    if _active is not None:
        _active.rearm()


def pytest_runtest_teardown(item):
    if _active is not None:
        _active.rearm()


def pytest_unconfigure(config):
    path = stop()
    if path:
        print(f'\n[ltb_trace] wrote {path}', file=sys.stderr)
