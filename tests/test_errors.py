"""Where static resolution and the models fail (pipeline/errors.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import errors  # noqa: E402  # pyright: ignore[reportMissingImports]


@pytest.mark.parametrize('kind, binding, obj, form', [
    ('name', 'import', None, 'imported name: f()'),
    ('name', 'param', None, 'parameter: f()'),
    ('name', None, None, 'other name: f()'),
    ('self', None, 'self', 'self.m()'),
    ('self', None, 'cls', 'self.m()'),
    ('super', None, 'super()', 'super().m()'),
    ('attribute', None, 'self.x', 'self.x.m()'),
    ('attribute', None, 'self.x.y', 'self.x.m()'),
    ('attribute', 'param', 'p', 'parameter.m()'),
    ('attribute', 'param', 'p.q', 'parameter.m()'),
    ('attribute', 'param', 'p[0]', 'expression.m()'),
    ('attribute', 'import', 'mod.sub', 'imported.m()'),
    ('attribute', None, 'v', 'other variable.m()'),
    ('attribute', None, 'selfish.x', 'other variable.m()'),
    ('attribute', None, 'v.w', 'other variable.m()'),
    ('attribute', None, 'f(x)', 'expression.m()'),
    ('attribute', None, 'self.f()', 'expression.m()'),
    ('attribute', 'import', 'mod.f()', 'expression.m()'),
    ('dynamic', None, None, 'called result or getattr'),
    ('getattr', None, 'self', 'called result or getattr'),
])
def test_call_forms(kind, binding, obj, form):
    assert errors.call_form({'callee_kind': kind, 'callee_binding': binding, 'callee_obj': obj}) == form
    assert form in errors.FORMS


def _graph():
    """Base ← A, B (siblings); Other stands alone; Fake(Base) in a test file."""
    def cls(i, line, path='m.py'):
        return {'id': i, 'type': 'CLASS', 'name': i, 'path': path, 'language': 'python', 'line_start': line, 'line_end': line + 2}

    def fn(i, name, line, type_='METHOD', path='m.py'):
        return {'id': i, 'type': type_, 'name': name, 'path': path, 'language': 'python', 'line_start': line, 'line_end': line}
    nodes = [cls('Base', 1), fn('base_go', 'go', 2), cls('A', 10), fn('a_go', 'go', 11), fn('a_init', '__init__', 12, 'CONSTRUCTOR'),
             cls('B', 20), fn('b_go', 'go', 21), cls('Other', 30), fn('other_go', 'go', 31), fn('free_go', 'go', 40, 'FUNCTION'),
             fn('stop', 'stop', 41, 'FUNCTION'), fn('free_go_2', 'go', 42, 'FUNCTION'), fn('base_halt', 'halt', 3),
             fn('other_init', '__init__', 32, 'CONSTRUCTOR'), cls('Fake', 1, 'tests/t.py'), fn('fake_go', 'go', 2, path='tests/t.py')]
    edges = [{'source': c, 'target': 'Base', 'type': 'INHERITS'} for c in ('A', 'B', 'Fake')]
    return errors.Owners({'nodes': nodes, 'edges': edges, 'call_sites': []}, test_roots=())


@pytest.mark.parametrize('name, right, chosen, candidates, expected', [
    ('go', ['a_go'], 'b_go', ['b_go'], 'target is no candidate'),
    ('go', ['a_go', 'fake_go'], None, [], 'target is no candidate'),
    ('go', ['fake_go'], 'a_go', ['a_go', 'fake_go'], 'targets only in test code'),
    ('go', ['a_go', 'fake_go'], 'b_go', ['a_go', 'b_go', 'fake_go'], 'same name, same class family'),
    ('A', ['a_init'], 'stop', ['a_init', 'stop'], 'constructor'),
    ('__init__', ['a_init'], 'other_init', ['a_init', 'other_init'], 'same name, unrelated owner'),
    ('f', ['stop'], 'a_go', ['a_go', 'stop'], 'indirect call'),
    (None, ['stop'], 'a_go', ['a_go', 'stop'], 'indirect call'),
    ('go', ['a_go'], 'base_go', ['a_go', 'base_go'], 'same name, same class family'),
    ('go', ['base_go'], 'a_go', ['a_go', 'base_go'], 'same name, same class family'),
    ('go', ['a_go'], 'b_go', ['a_go', 'b_go'], 'same name, same class family'),
    ('go', ['a_go'], 'other_go', ['a_go', 'other_go'], 'same name, unrelated owner'),
    ('go', ['free_go'], 'a_go', ['a_go', 'free_go'], 'same name, unrelated owner'),
    ('go', ['free_go'], 'free_go_2', ['free_go', 'free_go_2'], 'same name, unrelated owner'),
    ('go', ['base_halt', 'other_go'], 'a_go', ['a_go', 'base_halt', 'other_go'], 'same name, unrelated owner'),
    ('go', ['a_go', 'other_go'], 'b_go', ['a_go', 'b_go', 'other_go'], 'same name, same class family'),
    ('go', ['a_go'], 'stop', ['a_go', 'stop'], 'a candidate with another name'),
])
def test_error_types(name, right, chosen, candidates, expected):
    assert errors.error_type(_graph(), name, right, chosen, candidates) == expected
    assert expected in errors.TYPES


def test_sample_is_random_fixed_and_from_the_right_errors():
    found = [{'type': t, 'site': i} for i, t in enumerate([errors.TYPES[0], errors.TYPES[1], *errors.TYPES[2:]] * 20)]
    a, b = errors.sample(found, 30), errors.sample(found, 30)
    assert a == b and len({e['site'] for e in a}) == 30
    assert not {e['type'] for e in a} & {'target is no candidate', 'targets only in test code'}


def test_wilson_interval():
    low, high = errors.wilson(5, 10)
    assert (round(low, 3), round(high, 3)) == (.237, .763)
    assert errors.wilson(0, 60)[0] == 0


def test_analyse_counts_only_src_sites_and_the_first_five(tmp_path):
    """A test-code site is left out, ``ltb_right`` counts right resolved sites, "first five" is five."""
    def write(path, *rows, lines=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(map(json.dumps, rows)) if lines else json.dumps(rows[0]))
    fns = [{'id': f'f{i}', 'type': 'FUNCTION', 'name': 'go', 'path': 'm.py', 'language': 'python', 'line_start': i, 'line_end': i}
           for i in range(1, 8)]
    ids = [n['id'] for n in fns]
    work, run = tmp_path / 'work', tmp_path / 'run'
    write(work / 'data' / 'p' / 'graph.json', {'nodes': fns, 'edges': [], 'call_sites': []})
    write(work / 'data' / 'p' / 'stats.json', {'test_roots': []})
    write(work / 'dataset' / 'cv_folds.json', {'k': 5, 'projects': {'p': {'fold': 0}}})

    def site(i, right, site_class='main', **more):
        return {'project': 'p', 'site_id': i, 'fold': 0, 'labels': [right], 'site_class': site_class, 'is_test_code': False,
                'ltb_correct': None, 'callee_kind': 'name', 'callee_binding': None, 'callee_obj': None, 'callee_name': 'go'} | more
    examples = [site('fifth', 'f5'), site('sixth', 'f6'), site('in_test', 'f5', is_test_code=True),
                site('ok', 'f1', 'resolved_edge', ltb_correct=True), site('bad', 'f1', 'resolved_edge', ltb_correct=False)]
    write(work / 'dataset' / 'cv_examples.jsonl', *examples, lines=True)
    open_sites = ['fifth', 'sixth', 'in_test']
    write(run / 'candidates.jsonl', *({'project': 'p', 'site_id': s, 'candidates': {i: ['name'] for i in ids}, 'arity_key': None}
                                      for s in open_sites), lines=True)
    write(run / 'arity.json', {})
    for m in errors.METHODS:
        write(run / f'predictions-{m}.jsonl', *({'project': 'p', 'site_id': s, 'fold': 0, 'ranked': ids, 'confidence': .5,
                                                'confidence_as_val': .5} for s in open_sites), lines=True)
    r = errors.analyse(work, run, run, run)
    form = r['forms']['other name: f()']
    assert (form['sites'], form['ltb_right'], form['unresolved']) == (4, 1, 2)
    assert {e['site_id']: e['in_first_5'] for e in r['errors']['gnn']} == {'fifth': True, 'sixth': False}
