"""Candidate generation (pipeline/pycg_run.py, candidates.py, candidates_report.py)."""

import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import candidates  # noqa: E402  # pyright: ignore[reportMissingImports]
import candidates_report as report  # noqa: E402  # pyright: ignore[reportMissingImports]
import ltb  # noqa: E402  # pyright: ignore[reportMissingImports]
import pycg_run  # noqa: E402  # pyright: ignore[reportMissingImports]


def _arity(lo=0, hi=0, varargs=False, varkw=False, names=(), required_kw=()):
    return {'min_positional': lo, 'max_positional': None if varargs else hi, 'has_varargs': varargs,
            'has_varkw': varkw, 'keyword_names': list(names), 'required_keyword_only': list(required_kw)}


def _fn(i, name, line, type_='FUNCTION', path='pkg/m.py', language='python', **arity):
    return {'id': i, 'type': type_, 'name': name, 'path': path, 'language': language,
            'line_start': line, 'arity': _arity(**arity)}


def _site(i, name, line=1, n_args=0, kwargs=(), star=False, star_kw=False, path='pkg/m.py'):
    return {'id': i, 'path': path, 'line': line, 'col': 0, 'end_line': line, 'end_col': 9,
            'callee_name': name, 'callee_kind': 'name', 'n_args': n_args, 'n_kwargs': len(kwargs),
            'kwarg_names': list(kwargs), 'has_star_args': star, 'has_star_kwargs': star_kw}


def _cls(i, name, line):
    return {'id': i, 'type': 'CLASS', 'name': name, 'path': 'pkg/m.py', 'language': 'python',
            'line_start': line}


GRAPH = {
    'nodes': [
        _fn('f2', 'go', 20, lo=1, hi=1), _fn('f1', 'go', 10), _fn('js', 'go', 1, path='a.js', language='javascript'),
        _cls('A', 'A', 30), _fn('Ai', '__init__', 31, 'CONSTRUCTOR'),
        _cls('B', 'B', 40), _cls('C', 'C', 50), _fn('Ci', '__init__', 51, 'CONSTRUCTOR', lo=2, hi=2),
        _cls('D', 'D', 60), _cls('Lonely', 'Lonely', 70),
    ],
    'edges': [
        {'source': 'A', 'target': 'Ai', 'type': 'CLASS_CONTAINS'},
        {'source': 'C', 'target': 'Ci', 'type': 'CLASS_CONTAINS'},
        {'source': 'B', 'target': 'A', 'type': 'INHERITS'},
        {'source': 'D', 'target': 'B', 'type': 'INHERITS'},
        {'source': 'D', 'target': 'C', 'type': 'INHERITS'},
        {'source': 'C', 'target': 'A', 'type': 'INHERITS'},
    ],
    'call_sites': [],
}


def _pycg(calls, root_file='m.py', module='m'):
    defs = {module: {'kind': 'module', 'module': module, 'lines': [1, 99]},
            f'{module}.go': {'kind': 'function', 'module': module, 'lines': [10, 12]},
            f'{module}.<lambda1>': {'kind': 'function', 'module': module, 'lines': [5, 5]}}
    return {'modules': {module: {'file': root_file}}, 'definitions': defs, 'calls': {module: calls}}


def _call(line, callees, **extra):
    return {'line': line, 'col': 0, 'end': [line, 9], 'callees': callees, **extra}


# ── name and class rules ──────────────────────────────────────────────────

def test_name_candidates_are_sorted_and_python_only():
    c = candidates.ProjectCandidates(GRAPH)
    assert list(c.for_site(_site('s', 'go'))['candidates'].items()) == [('f1', ['name']), ('f2', ['name'])]
    everything = candidates.ProjectCandidates(GRAPH, python_only=False)
    assert set(everything.for_site(_site('s', 'go'))['candidates']) == {'f1', 'f2', 'js'}


@pytest.mark.parametrize('cls, init', [('A', 'Ai'), ('B', 'Ai'), ('C', 'Ci'), ('D', 'Ai')])
def test_class_name_gives_its_own_or_inherited_init(cls, init):
    got = candidates.ProjectCandidates(GRAPH).for_site(_site('s', cls))
    assert got['candidates'] == {init: ['class']} and got['arity_key'] is None


def test_inheritance_cycle_ends():
    g = {'nodes': [_cls('X', 'X', 1), _cls('Y', 'Y', 2)], 'call_sites': [],
         'edges': [{'source': 'X', 'target': 'Y', 'type': 'INHERITS'},
                   {'source': 'Y', 'target': 'X', 'type': 'INHERITS'}]}
    assert candidates.ProjectCandidates(g).for_site(_site('s', 'X'))['candidates'] == {}


# ── arity rule ────────────────────────────────────────────────────────────

def test_arity_only_when_every_other_source_is_empty():
    c = candidates.ProjectCandidates(GRAPH)
    assert c.for_site(_site('s', 'go', n_args=7))['arity_key'] is None
    for name in ('callback', None, 'Lonely'):
        row = c.for_site(_site('s', name, n_args=1))
        assert row['candidates'] == {} and c.arity_candidates(row['arity_key']) == ['f2']


@pytest.mark.parametrize('arity, site, ok', [
    (dict(lo=1, hi=2), dict(n_args=0), False),
    (dict(lo=1, hi=2), dict(n_args=2), True),
    (dict(lo=1, hi=2), dict(n_args=3), False),
    (dict(lo=1, varargs=True), dict(n_args=9), True),
    (dict(lo=1, hi=2, names=['a', 'b']), dict(kwargs=['a']), True),
    (dict(lo=1, hi=2, names=['a', 'b']), dict(n_args=1, kwargs=['z']), False),
    (dict(lo=1, hi=2, names=['a', 'b'], varkw=True), dict(n_args=1, kwargs=['z']), True),
    (dict(hi=0, names=['k'], required_kw=['k']), dict(), False),
    (dict(hi=0, names=['k'], required_kw=['k']), dict(kwargs=['k']), True),
    (dict(hi=0, names=['k'], required_kw=['k']), dict(star_kw=True), True),
    (dict(lo=2, hi=2), dict(star=True), True),
    (dict(lo=2, hi=2), dict(n_args=3, star=True), False),
    (dict(lo=2, hi=2), dict(star_kw=True), True),
])
def test_arity_rule(arity, site, ok):
    key = candidates.arity_key(_site('s', None, **site))
    assert candidates.arity_fits(_arity(**arity), key) is ok


# ── PyCG ──────────────────────────────────────────────────────────────────

def test_pycg_targets_join_by_position_and_definition_line():
    doc = _pycg([_call(1, ['m.go', 'builtins.len']), _call(2, ['m.go'], implicit='with'),
                 _call(3, ['builtins.len']), _call(4, [], unresolved='no value'), _call(5, ['m.<lambda1>'])])
    c = candidates.ProjectCandidates(GRAPH, pycg_run.site_targets(doc, 'pkg', GRAPH))
    rows = {line: c.for_site(_site('s', 'nope', line=line)) for line in range(1, 7)}
    assert rows[1]['candidates'] == {'f1': ['pycg']}        # f2 has the same name, another line
    assert [rows[n]['pycg'] for n in range(1, 7)] == [
        'project', 'unmatched', 'outside', 'unresolved', 'outside', 'unmatched']
    assert all(rows[n]['arity_key'] for n in range(2, 7))


def test_one_candidate_keeps_every_source():
    c = candidates.ProjectCandidates(GRAPH, pycg_run.site_targets(_pycg([_call(1, ['m.go'])]), 'pkg', GRAPH))
    assert c.for_site(_site('s', 'go'))['candidates'] == {'f1': ['name', 'pycg'], 'f2': ['name']}


def test_package_root():
    assert pycg_run.package_root(['src/click/core.py', 'tests/t.py']) == 'src'
    assert pycg_run.package_root(['src/__init__.py', 'src/a.py']) == ''
    assert pycg_run.package_root(['celery/app.py']) == ''


@pytest.mark.parametrize('layout', ['', 'src/'])
def test_end_to_end_with_the_real_analysers(tmp_path, layout):
    repo = tmp_path / 'proj'
    pkg = repo / layout / 'pkg'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    # a project file named like a stdlib module must not shadow PyCG's own imports
    (repo / 'ast.py').write_text('raise RuntimeError("imported the analysed project")\n')
    (pkg / 'm.py').write_text(textwrap.dedent('''\
        class Base:
            def __init__(self):
                self.hook = None

        class Child(Base):
            pass

        def target(x):
            return x

        def apply(callback, é="ü"):
            return callback(1), "é", callback(2)

        def main():
            Child()
            return apply(target)
    '''), encoding='utf-8')
    graph_path = tmp_path / 'graph.json'
    graph = ltb.analyze(repo, graph_path)
    record = pycg_run.run_project(repo, graph, tmp_path / 'pycg.json')
    assert record['root'] == layout.rstrip('/') and not record['failed_modules']
    doc = json.loads((tmp_path / 'pycg.json').read_text())
    c = candidates.ProjectCandidates(graph, pycg_run.site_targets(doc, record['root'], graph))
    names = {n['id']: n['name'] for n in graph['nodes']}
    got = [(s['callee_name'], {names[k]: v for k, v in c.for_site(s)['candidates'].items()})
           for s in graph['call_sites'] if s['path'].endswith('m.py')]
    assert got.count(('callback', {'target': ['pycg']})) == 2      # columns after non-ASCII text too
    assert ('Child', {'__init__': ['class', 'pycg']}) in got
    assert ('apply', {'apply': ['name', 'pycg']}) in got


# ── files: no runtime field reaches the candidates ────────────────────────

RUNTIME = ('labels', 'label_qualnames', 'polymorphic', 'instantiation', 'observations', 'ltb_correct')


@pytest.fixture
def work(tmp_path):
    graph = {**GRAPH, 'call_sites': [_site('s1', 'go', 1), _site('s2', 'A', 2), _site('s3', 'cb', 3, n_args=1),
                                     _site('s4', 'go', 4), _site('s5', 'other', 5), _site('s6', 'go', 6)]}
    for d in ('data/p', 'dataset', 'pycg'):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / 'data/p/graph.json').write_text(json.dumps(graph))
    (tmp_path / 'data/runs.jsonl').write_text('{"project": "p", "status": "ok"}\n')
    (tmp_path / 'pycg/p.json').write_text(json.dumps(_pycg([_call(1, ['m.go'])])))
    (tmp_path / 'pycg/projects.jsonl').write_text('{"project": "p", "root": "pkg"}\n')

    def label(i, kind, test=False, status='external'):
        return {'site_id': i, 'label_kind': kind, 'is_test_code': test, 'ltb_status': status}
    (tmp_path / 'data/p/labels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in (
        label('s1', 'project'), label('s4', 'library'), label('s5', 'library', test=True),
        label('s6', 'library', status='resolved'))))

    def ex(i, labels, inst=False):
        return {'project': 'p', 'site_id': i, 'labels': labels, 'label_qualnames': labels, 'fold': 0,
                'polymorphic': len(labels) > 1, 'instantiation': inst, 'observations': 1,
                'ltb_correct': None, 'site_class': 'main'}
    _write(tmp_path, [ex('s1', ['f2']), ex('s2', ['Ai'], inst=True), ex('s3', ['f1'])])
    return tmp_path


def _write(work, examples):
    (work / 'dataset/cv_examples.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in examples))


def _build(work):
    return candidates.build(work / 'data', work / 'dataset', work / 'pycg')


def test_build_covers_examples_and_src_library_sites(work):
    rows, _ = _build(work)
    assert [r['site_id'] for r in rows] == ['s1', 's2', 's3', 's4']
    assert not any(k in r for r in rows for k in RUNTIME)


def test_candidates_do_not_depend_on_runtime_fields(work):
    before = _build(work)
    ex = [json.loads(line) for line in (work / 'dataset/cv_examples.jsonl').read_text().splitlines()]
    _write(work, [{k: v for k, v in e.items() if k not in RUNTIME} for e in ex])
    assert _build(work) == before


def test_saved_candidates_load_back_with_arity_expanded(work):
    rows, arity = _build(work)
    candidates.save(work / 'out', rows, arity)
    got = candidates.load(work / 'out')
    assert got['p', 's1'] == {'f1': ['name', 'pycg'], 'f2': ['name']}
    assert got['p', 's3'] == {'f2': ['arity']}


# ── report: a miss stays in the denominator ───────────────────────────────

def test_report_counts_sites_without_the_right_candidate_as_misses(work):
    rows, arity = _build(work)
    candidates.save(work / 'out', rows, arity)
    r = report.analyse(work / 'data', work / 'dataset', work / 'out')
    everything = r['groups']['all']
    assert (everything['n'], everything['hit']) == (3, 2)         # s3: candidates, all wrong
    assert r['groups']['only wrong candidates']['n'] == 1
    assert r['groups']['union empty']['n'] == 1 and r['groups']['union empty']['hit'] == 0
    assert (r['groups']['instantiation']['n'], r['groups']['instantiation']['hit']) == (1, 1)
    assert r['pycg']['contains'] == 0 and r['pycg']['answered'] == 1 and r['pycg']['matched'] == 1
    assert r['ceilings']['name'] == 1 and r['ceilings']['name + class'] == 2
    assert r['library']['n'] == 1 and r['library']['with non-arity candidates'] == 1
    assert r['recall by project']['n'] == 1 and 'by project 66.67% (n = 1)' in report.markdown(r)


def test_project_mean_counts_only_projects_with_evaluation_sites(work):
    with open(work / 'data/runs.jsonl', 'a') as f:
        f.write('{"project": "empty", "status": "ok"}\n')
    for src, dst in (('data/p/graph.json', 'data/empty/graph.json'), ('pycg/p.json', 'pycg/empty.json')):
        (work / dst).parent.mkdir(exist_ok=True)
        (work / dst).write_text((work / src).read_text())
    (work / 'data/empty/labels.jsonl').write_text('')
    with open(work / 'pycg/projects.jsonl', 'a') as f:
        f.write('{"project": "empty", "root": "pkg"}\n')
    candidates.save(work / 'out', *_build(work))
    assert report.analyse(work / 'data', work / 'dataset', work / 'out')['recall by project']['n'] == 1
