"""The strong rule (pipeline/baselines.py, ``StrongRule``): each of its keys on its own."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import baselines  # noqa: E402  # pyright: ignore[reportMissingImports]

# One file, so the order of (d) is the order of the lines. The call is in Own.run.
#   Grand  <-  Base  <-  Own  <-  Sub          Other          go()
CLASSES = {'Grand': (1, 10), 'Base': (11, 20), 'Own': (21, 40), 'Sub': (41, 50), 'Other': (51, 60)}
LINES = ['grand_go', 'base_go', 'own_go', 'sub_go', 'other_go', 'free_go']


def _arity(lo, hi):
    return {'min_positional': lo, 'max_positional': hi, 'has_varargs': False, 'has_varkw': False,
            'keyword_names': [], 'required_keyword_only': []}


def _node(i, type_, name, start, end, arity=None):
    return {'id': i, 'type': type_, 'name': name, 'path': 'm.py', 'language': 'python', 'line_start': start,
            'line_end': end, 'qualname': name, **({'arity': arity} if arity else {})}


def _graph(kind='self', obj='self', n_args=0, arities=None, caller='own_run'):
    arities = arities or {}
    nodes = [{'id': 'file', 'type': 'FILE', 'name': 'm.py', 'path': 'm.py', 'language': 'python'}]
    for name, (a, b) in CLASSES.items():
        i = f'{name.lower()}_go'
        nodes += [_node(name.lower(), 'CLASS', name, a, b),
                  _node(i, 'METHOD', 'go', a + 1, a + 2, arities.get(i, _arity(0, 0)))]
    nodes += [_node('own_run', 'METHOD', 'run', 24, 30, _arity(0, 0)),
              _node('free_go', 'FUNCTION', 'go', 61, 62, arities.get('free_go', _arity(0, 0)))]
    edges = [{'source': a, 'target': b, 'type': 'INHERITS'}
             for a, b in (('base', 'grand'), ('own', 'base'), ('sub', 'own'))]
    site = {'id': 'cs', 'path': 'm.py', 'caller': caller, 'line': 25, 'col': 8, 'end_line': 25, 'end_col': 20,
            'callee_name': 'go', 'callee_kind': kind, 'callee_obj': obj, 'n_args': n_args, 'kwarg_names': [],
            'has_star_args': False, 'has_star_kwargs': False}
    return {'nodes': nodes, 'edges': edges, 'call_sites': [site]}


def _ranked(cands=None, reverse_ties=False, **kw):
    cands = cands or {i: ['name'] for i in LINES}
    return baselines.StrongRule(_graph(**kw)).rank('cs', cands, reverse_ties)


@pytest.mark.parametrize('kind, obj, form', [
    ('super', 'super()', 'super'), ('super', 'super(Own, self)', 'super'), ('self', 'self', 'self'),
    ('attribute', 'cls', 'self'), ('attribute', 'self.x', 'object'), ('attribute', 'os.path', 'object'),
    ('name', None, 'other'), ('dynamic', None, 'other'), ('getattr', None, 'other')])
def test_call_form(kind, obj, form):
    assert baselines.call_form({'callee_kind': kind, 'callee_obj': obj}) == form


def test_without_a_rule_that_applies_the_order_is_that_of_d():
    assert _ranked(kind='name', obj=None) == LINES
    assert _ranked(kind='name', obj=None, reverse_ties=True) == LINES[::-1]   # one file: only the line decides


def test_self_call_own_class_then_superclasses_then_subclasses():
    assert _ranked() == ['own_go', 'grand_go', 'base_go', 'sub_go', 'other_go', 'free_go']


def test_cls_call_is_a_self_call():
    assert _ranked(kind='attribute', obj='cls') == _ranked()


def test_super_call_superclasses_first():
    assert _ranked(kind='super', obj='super()') == ['grand_go', 'base_go', 'own_go', 'sub_go', 'other_go', 'free_go']
    # the superclasses come first in the file too: with the lines reversed they must still lead
    assert _ranked(kind='super', obj='super()', reverse_ties=True) == [
        'base_go', 'grand_go', 'free_go', 'other_go', 'sub_go', 'own_go']


def test_call_on_another_object_puts_the_own_class_last():
    for obj in ('x', 'self.x'):
        assert _ranked(kind='attribute', obj=obj) == ['grand_go', 'base_go', 'sub_go', 'other_go', 'free_go', 'own_go']


def test_candidates_that_accept_the_arguments_first():
    takes_one = {i: _arity(1, 1) for i in ('sub_go', 'free_go', 'own_go')}
    assert _ranked(kind='name', obj=None, n_args=1, arities=takes_one) == [
        'own_go', 'sub_go', 'free_go', 'grand_go', 'base_go', 'other_go']


def test_the_class_family_comes_before_the_arguments():
    takes_one = {i: _arity(1, 1) for i in LINES if i != 'own_go'}
    assert _ranked(n_args=1, arities=takes_one)[0] == 'own_go'


def test_the_arguments_come_before_another_objects_class():
    only_own = {'own_go': _arity(1, 1)}
    assert _ranked(kind='attribute', obj='x', n_args=1, arities=only_own)[0] == 'own_go'


def test_pycg_first_and_arity_last():
    cands = {i: ['name'] for i in LINES} | {'other_go': ['name', 'pycg'], 'own_go': ['arity']}
    r = _ranked(cands)
    assert r[0] == 'other_go' and r[-1] == 'own_go'


def test_a_caller_outside_any_class_has_no_class_family():
    assert _ranked(caller='file') == LINES


def test_answer_and_its_kind():
    rule = baselines.StrongRule(_graph())
    a = rule.answer('cs', {'own_go': ['name'], 'other_go': ['name', 'pycg']}, 'outside')
    assert a == {'ranked': ['other_go', 'own_go'], 'kind': ('pycg', '1', 0, True)}
    a = rule.answer('cs', {'own_go': ['name'], 'base_go': ['class']}, 'unresolved')
    assert a['kind'] == ('name', '2', 0, False)
    assert rule.answer('cs', {}, 'project') == {'ranked': [], 'kind': None}
