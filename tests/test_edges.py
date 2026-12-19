"""Edge-level comparison (pipeline/edges.py)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import edges  # noqa: E402  # pyright: ignore[reportMissingImports]


def _fn(i, line, path='m.py', type_='FUNCTION'):
    return {'id': i, 'type': type_, 'name': i, 'path': path, 'language': 'python', 'line_start': line}


def _site(i, caller, line, status='external', target=None, path='m.py'):
    return {'id': i, 'caller': caller, 'path': path, 'line': line, 'col': 0, 'end_line': line, 'end_col': 5,
            'status': status, 'target': target}


GRAPH = {
    'nodes': [_fn('a', 1), _fn('b', 3), _fn('c', 5), _fn('C', 7, type_='CLASS'),
              _fn('t', 1, 'tests/test_m.py'), _fn('fake', 3, 'tests/test_m.py'),
              {'id': 'file', 'type': 'FILE', 'name': 'm.py', 'path': 'm.py', 'language': 'python'},
              {'id': 'ext', 'type': 'EXTERNAL', 'name': 'ext'}],
    'edges': [{'source': 'a', 'target': 'b', 'type': 'CALLS', 'call_site': 's1'},
              {'source': 'a', 'target': 'ext', 'type': 'CALLS', 'call_site': 's2'},
              {'source': 'a', 'target': 'C', 'type': 'CALLS', 'call_site': 's3'},
              {'source': 'b', 'target': 'c', 'type': 'CALLS', 'call_site': 's4'},
              {'source': 't', 'target': 'a', 'type': 'CALLS', 'call_site': 's5'},
              {'source': 'file', 'target': 'a', 'type': 'CONTAINS'}],
    'call_sites': [_site('s1', 'a', 2, 'resolved', 'b'), _site('s2', 'a', 20), _site('s3', 'a', 21, 'resolved', 'C'),
                   _site('s4', 'b', 4, 'resolved', 'c'), _site('s5', 't', 2, 'resolved', 'a', 'tests/test_m.py'),
                   _site('s6', 'b', 22), _site('s7', 'c', 6)],
}
LABELS = [
    {'site_id': 's1', 'caller': 'a', 'ltb_status': 'resolved', 'label_kind': 'project', 'is_test_code': False, 'runtime_callees': ['b']},
    {'site_id': 's2', 'caller': 'a', 'ltb_status': 'external', 'label_kind': 'project', 'is_test_code': False, 'runtime_callees': ['c', 'fake']},
    {'site_id': 's5', 'caller': 't', 'ltb_status': 'resolved', 'label_kind': 'project', 'is_test_code': True, 'runtime_callees': ['a']},
    {'site_id': 's6', 'caller': 'b', 'ltb_status': 'external', 'label_kind': 'library', 'is_test_code': False, 'runtime_callees': []},
    {'site_id': 's7', 'caller': 'c', 'ltb_status': 'external', 'label_kind': 'unmapped', 'is_test_code': False, 'runtime_callees': []},
]
RUNTIME = [('a', 'b'), ('a', 'c'), ('a', 'fake'), ('file', 'a'), ('t', 'a')]


@pytest.fixture
def project():
    return edges.ProjectEdges('p', GRAPH, LABELS, RUNTIME, test_roots=())


def test_reference_holds_the_edges_of_src_callers(project):
    assert project.reference == {('a', 'b'), ('a', 'c'), ('a', 'fake'), ('file', 'a')}
    assert project.outside_tests == {('a', 'b'), ('a', 'c'), ('file', 'a')}


def test_ltb_edges_go_to_functions_from_src(project):
    """Not to externals or classes, and s4 never ran: in the graph, but nobody can judge it."""
    assert project.ltb.edges == {('a', 'b'), ('b', 'c')}
    assert project.ltb.judged == {('a', 'b')}


def test_the_ceiling_adds_every_target_of_the_unresolved_sites(project):
    assert project.ceiling.edges == {('a', 'b'), ('b', 'c'), ('a', 'c'), ('a', 'fake')}


def test_completion_adds_the_first_answer_above_the_threshold(project):
    preds = {('p', 's2'): {'ranked': ['c', 'b'], 'confidence': .8}, ('p', 's6'): {'ranked': ['a'], 'confidence': .5},
             ('q', 's2'): {'ranked': ['a'], 'confidence': 1.}}
    every = project.completed(preds, -1.)
    assert every.edges == project.ltb.edges | {('a', 'c'), ('b', 'a')}
    assert every.judged == {('a', 'b'), ('a', 'c'), ('b', 'a')}
    assert project.completed(preds, .8).edges == project.ltb.edges | {('a', 'c')}
    assert project.completed(preds, None).edges == project.ltb.edges


def test_only_executed_unresolved_sites_are_completed(project):
    """s1 is resolved, s7 reached something that is neither project nor library code."""
    preds = {('p', s): {'ranked': ['a'], 'confidence': 1.} for s in ('s1', 's7')}
    assert project.completed(preds, -1.).edges == project.ltb.edges


def test_targets_in_test_code_are_left_out_of_the_second_recall(project):
    preds = {('p', 's2'): {'ranked': ['fake'], 'confidence': .8}}
    r = edges.score([project], {'p': project.completed(preds, -1.)}, {'p': 0})
    assert (r['hits'], r['hits_outside_tests']) == (2, 1)


def test_no_answer_adds_no_edge(project):
    assert project.completed({('p', 's2'): {'ranked': [], 'confidence': None}}, -1.).edges == project.ltb.edges


DOC = {
    'modules': {'m': {'file': 'm.py'}, 'tests.test_m': {'file': 'tests/test_m.py'}},
    'definitions': {
        'm': {'kind': 'module', 'module': 'm', 'lines': [1, 9]},
        'm.a': {'kind': 'function', 'module': 'm', 'lines': [1, 2]},
        'm.b': {'kind': 'function', 'module': 'm', 'lines': [3, 4]},
        'm.c': {'kind': 'function', 'module': 'm', 'lines': [5, 6]},
        'm.a.<lambda>': {'kind': 'function', 'module': 'm', 'lines': [2, 2]},
        'tests.test_m.t': {'kind': 'function', 'module': 'tests.test_m', 'lines': [1, 2]}},
    'calls': {
        'm.a': [{'line': 20, 'col': 0, 'end': [20, 5], 'callees': ['m.b', 'm.c', '<builtin>.len']},
                {'line': 30, 'col': 0, 'end': [30, 5], 'callees': ['m.c'], 'implicit': 'with'}],
        'm.a.<lambda>': [{'line': 22, 'col': 0, 'end': [22, 5], 'callees': ['m.a']},
                         {'line': 31, 'col': 0, 'end': [31, 5], 'callees': ['m.a']}],
        'm': [{'line': 9, 'col': 0, 'end': [9, 5], 'callees': ['m.a']}],
        'tests.test_m.t': [{'line': 2, 'col': 0, 'end': [2, 5], 'callees': ['m.b']}]},
}


def test_pycg_graph(project):
    """Every target is an edge. At an LTB site the caller is the site's (s6: b, not PyCG's lambda);
    elsewhere PyCG's own, and a caller with no node is left out. Only executed sites are judged."""
    g = project.pycg(DOC, '')
    assert g.edges == {('a', 'b'), ('a', 'c'), ('b', 'a'), ('file', 'a')}
    assert g.judged == {('a', 'b'), ('a', 'c'), ('b', 'a')}


def test_an_implicit_call_at_the_place_of_a_site_is_not_judged(project):
    doc = {**DOC, 'calls': {'m.b': [{'line': 22, 'col': 0, 'end': [22, 5], 'callees': ['m.a'], 'implicit': 'with'}]}}
    g = project.pycg(doc, '')
    assert g.edges == {('b', 'a')} and g.judged == set()


def test_union(project):
    u = project.ltb | edges.Graph({('x', 'y')}, {('x', 'y')})
    assert u.edges == project.ltb.edges | {('x', 'y')} and u.judged == {('a', 'b'), ('x', 'y')}


def test_score(project):
    preds = {('p', 's2'): {'ranked': ['c'], 'confidence': .8}, ('p', 's6'): {'ranked': ['a'], 'confidence': .5}}
    r = edges.score([project], {'p': project.completed(preds, -1.)}, {'p': 0})
    assert r['recall'] == 2 / 4 and r['recall_outside_tests'] == 2 / 3 and r['hits'] == 2
    assert (r['judged'], r['right'], r['precision']) == (3, 2, 2 / 3)
    assert (r['added_judged'], r['added_right'], r['added_precision']) == (2, 1, 1 / 2)
    assert r['edges'] == 4


def test_recall_difference_counts_edges():
    """One edge more out of four."""
    p = edges.ProjectEdges('p', GRAPH, LABELS, RUNTIME, test_roots=())
    more = p.ltb | edges.Graph({('a', 'c')}, set())
    d = edges.recall_difference([p], {'p': more}, {'p': p.ltb})
    assert d['n'] == 4 and d['difference'] == 1 / 4


def test_each_project_gets_the_predictions_and_threshold_of_the_rotation_that_tests_it():
    """Project p is in fold 1: rotation 1 tests it, rotation 0 only validated on it."""
    p = edges.ProjectEdges('p', GRAPH, LABELS, RUNTIME, test_roots=())
    tested = [{('p', 's2'): {'ranked': ['b'], 'confidence': .9}}, {('p', 's2'): {'ranked': ['c'], 'confidence': .6}}]
    selective = {t: {'rotations': [{'rotation': 1, 'threshold': x}, {'rotation': 0, 'threshold': y}]}
                 for t, x, y in (('0.8', .5, .95), ('0.9', .7, .1))}
    got = edges.completions([p], 'gnn', tested.__getitem__, selective, {'p': 1})
    assert {name: g['p'].edges - p.ltb.edges for name, g in got.items()} == {
        'LTB + gnn, every site': {('a', 'c')}, 'LTB + gnn, threshold for 80%': {('a', 'c')},
        'LTB + gnn, threshold for 90%': set()}


def test_an_edge_ltb_already_has_is_not_added(project):
    """s4 gives b -> c but never ran; an answer at s6 that repeats it adds nothing."""
    g = project.completed({('p', 's6'): {'ranked': ['c'], 'confidence': .5}}, -1.)
    assert edges.score([project], {'p': g}, {'p': 0})['added_judged'] == 0


def test_folds_are_averaged():
    ps = [edges.ProjectEdges(n, GRAPH, LABELS, RUNTIME, test_roots=()) for n in 'pqr']
    full = edges.Graph({('a', 'b'), ('a', 'c'), ('a', 'fake'), ('file', 'a')}, set())
    r = edges.score(ps, {'p': full, 'q': edges.Graph(), 'r': edges.Graph()}, {'p': 0, 'q': 1, 'r': 2})
    assert r['recall_fold_mean'] == pytest.approx(1 / 3)
