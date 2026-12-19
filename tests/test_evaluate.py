"""Metrics, thresholds (pipeline/evaluate.py) and rule baselines (pipeline/baselines.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import baselines  # noqa: E402  # pyright: ignore[reportMissingImports]
import evaluate  # noqa: E402  # pyright: ignore[reportMissingImports]


def _site(i, labels, project='p', fold=0, library=False, groups=()):
    return {'project': project, 'site_id': i, 'fold': fold, 'library': library,
            'labels': set(labels), 'groups': set(groups)}


def _pred(ranked, confidence=1.0):
    return {'ranked': ranked, 'confidence': confidence}


# ── ranking metrics ───────────────────────────────────────────────────────

def test_metrics_with_several_right_targets_and_misses_in_the_denominator():
    sites = [_site('a', ['x']), _site('b', ['y', 'z']), _site('c', ['q']), _site('d', ['x'])]
    preds = {('p', 'a'): _pred(['x', 'y']), ('p', 'b'): _pred(['n', 'z', 'm', 'k', 'l', 'y']),
             ('p', 'c'): _pred(['x']), ('p', 'd'): _pred([], None)}
    m = evaluate.ranking(sites, preds)
    assert m == {'n': 4, 'top1': 1 / 4, 'mrr': (1 + 1 / 2) / 4, 'recall@5': 2 / 4,
                 'labels@5': (1 + 1 / 2) / 4}


@pytest.mark.parametrize('rank, found', [(5, 1.0), (6, 0.0)])
def test_recall_at_5_ends_at_the_fifth_candidate(rank, found):
    ranked = [f'n{i}' for i in range(1, rank)] + ['x']
    m = evaluate.ranking([_site('a', ['x'])], {('p', 'a'): _pred(ranked)})
    assert (m['recall@5'], m['labels@5'], m['mrr']) == (found, found, 1 / rank)


def test_a_site_without_a_prediction_is_an_error_not_a_smaller_denominator():
    with pytest.raises(KeyError):
        evaluate.ranking([_site('a', ['x'])], {})


def test_summary_gives_micro_fold_and_project_means():
    sites = [_site('a', ['x'], 'p', 0), _site('b', ['x'], 'p', 0), _site('c', ['x'], 'p', 0),
             _site('a', ['x'], 'q', 1)]
    preds = {('p', 'a'): _pred(['x']), ('p', 'b'): _pred(['n']), ('p', 'c'): _pred(['n']),
             ('q', 'a'): _pred(['x'])}
    s = evaluate.summary(sites, preds)
    assert s['top1'] == 1 / 2 and s['top1_fold_mean'] == s['top1_project_mean'] == pytest.approx(2 / 3)
    assert s['top1_per_fold'] == {0: pytest.approx(1 / 3), 1: 1.0}


# ── precision and coverage ────────────────────────────────────────────────

def test_an_answer_at_a_library_site_is_wrong():
    sites = [_site('a', ['x']), _site('lib', [], library=True)]
    preds = {('p', 'a'): _pred(['x'], .9), ('p', 'lib'): _pred(['x'], .9)}
    got = evaluate.at_threshold(sites, preds, .5)
    assert got == {'answered': 2, 'correct': 1, 'precision': 1 / 2, 'project_sites': 1, 'resolved': 1.0}
    assert evaluate.at_threshold(sites[:1], preds, .5)['precision'] == 1.0


def test_threshold_is_the_lowest_one_that_reaches_the_precision():
    sites = [_site(str(i), ['x']) for i in range(4)]
    preds = {('p', '0'): _pred(['x'], .9), ('p', '1'): _pred(['n'], .8),
             ('p', '2'): _pred(['x'], .7), ('p', '3'): _pred(['n'], .1)}
    assert evaluate.pick_threshold(sites, preds, .6) == .7      # 2 of 3, although .8 gives 1 of 2
    assert evaluate.pick_threshold(sites, preds, .9) == .9
    wrong = {k: _pred(['n'], .5) for k in preds}
    assert evaluate.pick_threshold(sites, wrong, .9) is None
    assert evaluate.at_threshold(sites, wrong, None)['answered'] == 0


def test_a_precision_equal_to_the_target_is_enough():
    sites = [_site('a', ['x']), _site('b', ['x'])]
    preds = {('p', 'a'): _pred(['x'], .9), ('p', 'b'): _pred(['n'], .8)}
    assert evaluate.pick_threshold(sites, preds, .5) == .8


def test_equal_confidences_stand_or_fall_together():
    sites = [_site('a', ['x']), _site('b', ['x'])]
    preds = {('p', 'a'): _pred(['x'], .9), ('p', 'b'): _pred(['n'], .9)}
    assert evaluate.pick_threshold(sites, preds, .9) is None


def test_the_threshold_of_a_rotation_comes_from_its_validation_fold_only():
    fold_of = {f'p{f}': f for f in range(5)}
    sites = [_site(s, ['x'], p, f) for p, f in fold_of.items() for s in 'ab']
    # site a is right everywhere; b is wrong in fold 1 only, where it must raise rotation 0's threshold
    preds = {(s['project'], s['site_id']): _pred(['n' if (s['site_id'], s['fold']) == ('b', 1) else 'x'],
                                                 .9 if s['site_id'] == 'a' else .5) for s in sites}
    r = evaluate.selective(sites, lambda f: preds, fold_of, 5, .9)
    assert [x['threshold'] for x in r['rotations']] == [.9, .5, .5, .5, .5]
    assert (r['answered'], r['correct']) == (9, 8)               # rotation 1 tests the wrong b


# ── is a method better than another? ──────────────────────────────────────

def test_paired_difference_resamples_projects_not_sites():
    sites = [_site(str(i), ['x'], p, f) for p, f in (('p', 0), ('q', 1)) for i in range(50)]
    # one method gains 50 sites, all of them in one project
    a = {evaluate.key(s): _pred(['x']) for s in sites}
    b = {evaluate.key(s): _pred(['x' if s['project'] == 'q' else 'n']) for s in sites}
    d = evaluate.paired_difference(sites, a, b)
    assert d['difference'] == .5 and (d['low'], d['high']) == (0, 1)     # the other project alone shows nothing
    assert d['projects'] == {'better': 1, 'worse': 0, 'equal': 1}
    assert evaluate.paired_difference(sites, a, b) == d                  # seeded
    back = evaluate.paired_difference(sites, b, a)
    assert (back['difference'], back['low'], back['high']) == (-.5, -1, 0)


def test_report_compares_every_method_with_the_reference():
    fold_of = {f'p{f}': f for f in range(5)}
    sites = [_site('a', ['x'], p, f, groups=['a target outside test code'] if f else []) for p, f in fold_of.items()]
    good, bad = ({evaluate.key(s): _pred([i]) for s in sites} for i in 'xn')
    r = evaluate.report(sites, {'bad': lambda f: bad, 'good': lambda f: good}, fold_of, 5, reference='bad')
    d = r['methods']['good']['versus']
    assert d['all']['difference'] == 1 and (d['all']['n'], d['a target outside test code']['n']) == (5, 4)
    assert 'versus' not in r['methods']['bad']
    assert '| good | 5 | +100.0 | +100.0 to +100.0 |' in evaluate.markdown(r, 't')


# ── import proximity ──────────────────────────────────────────────────────

def _file(i, path):
    return {'id': i, 'type': 'FILE', 'name': path, 'path': path, 'language': 'python'}


def _fn(i, path, line=1, type_='FUNCTION'):
    return {'id': i, 'type': type_, 'name': 'go', 'path': path, 'language': 'python', 'line_start': line}


GRAPH = {
    'nodes': [_file('F', 'pkg/main.py'), _file('G', 'pkg/named.py'), _file('H', 'pkg/sub/mod.py'),
              _file('I', 'pkg/far.py'), _file('J', 'other/x.py'), _file('K', 'pkg/zz.py'),
              _fn('same', 'pkg/main.py', 50), _fn('named', 'pkg/named.py', 9), _fn('unnamed', 'pkg/named.py', 1),
              {**_fn('Cls', 'pkg/named.py', 20), 'type': 'CLASS', 'name': 'Cls'},
              _fn('method', 'pkg/named.py', 21, 'METHOD'), _fn('module', 'pkg/sub/mod.py'),
              _fn('hops', 'pkg/far.py'), _fn('away', 'other/x.py'), _fn('near', 'pkg/zz.py', 1),
              _fn('near2', 'pkg/zz.py', 2)],
    'edges': [{'source': 'F', 'target': 'named', 'type': 'IMPORTS'}, {'source': 'F', 'target': 'Cls', 'type': 'IMPORTS'},
              {'source': 'F', 'target': 'H', 'type': 'IMPORTS'}, {'source': 'H', 'target': 'I', 'type': 'IMPORTS'},
              {'source': 'Cls', 'target': 'method', 'type': 'CLASS_CONTAINS'}],
}


def test_import_proximity_levels():
    p = baselines.Proximity(GRAPH)
    level = {i: p.level('pkg/main.py', i) for i in
             ('same', 'named', 'method', 'unnamed', 'module', 'hops', 'near', 'away')}
    assert level == {'same': 0, 'named': 1, 'method': 1, 'unnamed': 2, 'module': 2, 'hops': 3,
                     'near': baselines.UNREACHABLE, 'away': baselines.UNREACHABLE}


def test_ranking_is_by_proximity_then_directory_then_position():
    p = baselines.Proximity(GRAPH)
    ids = ['away', 'near2', 'near', 'hops', 'module', 'unnamed', 'method', 'named', 'same']
    want = ['same', 'named', 'method', 'module', 'unnamed', 'hops', 'near', 'near2', 'away']
    want[3:5] = ['unnamed', 'module']                            # same level: named.py is in the same directory
    assert p.rank('pkg/main.py', ids) == p.rank('pkg/main.py', ids[::-1]) == want
    flipped = p.rank('pkg/main.py', ids, reverse_ties=True)
    assert flipped.index('near2') < flipped.index('near') < flipped.index('away')
    assert flipped[0] == 'same' and flipped.index('unnamed') < flipped.index('module')


# ── the methods ───────────────────────────────────────────────────────────

CANDS = {'same': ['name'], 'away': ['pycg'], 'hops': ['class'], 'named': ['name', 'pycg']}


def test_each_method_sees_its_own_candidates():
    p = baselines.Proximity(GRAPH)

    def ranked(m, c=CANDS):
        return baselines.answer(m, c, 'project', 'pkg/main.py', p)['ranked']
    assert ranked('ltb') == []
    assert ranked('name') == ['same', 'named']
    assert ranked('pycg') == ['named', 'away']                   # a nearer name candidate is not PyCG's
    assert ranked('pycg+name') == ['named', 'away', 'same', 'hops']
    assert ranked('pycg+name', {'hops': ['arity'], 'same': ['arity']}) == ['same', 'hops']
    assert ranked('name', {'hops': ['arity']}) == ranked('pycg', {'hops': ['arity']}) == []


def test_kind_of_answer():
    p = baselines.Proximity(GRAPH)

    def kind(m, c, status):
        return baselines.answer(m, c, status, 'pkg/main.py', p)['kind']
    assert kind('pycg+name', CANDS, 'project') == ('pycg', '2', 1, False)
    assert kind('pycg+name', {'same': ['name'], 'hops': ['class']}, 'outside') == ('name', '2', 0, True)
    assert kind('name', {'same': ['name']}, 'outside') == ('name', '1', 0, False)   # (b) has no PyCG
    assert kind('pycg+name', {'away': ['arity']}, 'unresolved') == ('arity', '1', 4, False)
    assert kind('pycg', {'same': ['name']}, 'outside') is None


def test_confidence_is_learned_from_the_given_sites_only():
    sites = [_site('a', ['x']), _site('b', ['x']), _site('lib', [], library=True), _site('z', ['x'], 'q', 1)]
    answers = {('p', 'a'): {'ranked': ['x'], 'kind': 'k'}, ('p', 'b'): {'ranked': ['n'], 'kind': 'k'},
               ('p', 'lib'): {'ranked': ['x'], 'kind': 'k'}, ('q', 'z'): {'ranked': ['x'], 'kind': 'new'}}
    c = baselines.confidences(sites[:3], answers)
    assert c(answers['p', 'a']) == 2 / 5                         # 1 of 3 right, library site included
    assert c(answers['q', 'z']) == 1 / 2 and c({'ranked': [], 'kind': None}) is None


def test_a_rotation_learns_its_confidence_from_its_training_folds_only():
    fold_of = {f'p{f}': f for f in range(5)}
    sites = [_site('a', ['x'], p, f) for p, f in fold_of.items()]
    # right in folds 2, 3, 4 = the training folds of rotation 0; wrong in its test (0) and validation fold (1)
    answers = {evaluate.key(s): {'ranked': ['x' if s['fold'] > 1 else 'n'], 'kind': 'k'} for s in sites}
    r = baselines.rotation_predictions(sites, answers, fold_of, 5)
    assert {k: p['confidence'] for k, p in r[0].items()} == {('p0', 'a'): 4 / 5, ('p1', 'a'): 4 / 5}
    assert r[2]['p2', 'a']['confidence'] == 2 / 5                # trains on folds 0, 1, 4


# ── loading: every evaluation site once, library sites beside them ────────

def test_load_sites(tmp_path):
    (tmp_path / 'data/p').mkdir(parents=True)
    (tmp_path / 'dataset').mkdir()
    (tmp_path / 'cand').mkdir()
    (tmp_path / 'data/p/graph.json').write_text(json.dumps({
        'nodes': [_fn('f', 'pkg/m.py'), _fn('t', 'checks/m.py')], 'edges': [], 'call_sites': []}))
    (tmp_path / 'data/p/stats.json').write_text('{"test_roots": ["checks"]}')
    (tmp_path / 'data/p/labels.jsonl').write_text(json.dumps(
        {'site_id': 'l', 'label_kind': 'library', 'ltb_status': 'external', 'is_test_code': False,
         'path': 'pkg/m.py'}) + '\n')

    def ex(i, labels, cls='main', inst=False):
        return {'project': 'p', 'site_id': i, 'labels': labels, 'site_class': cls, 'fold': 2,
                'instantiation': inst, 'path': 'pkg/m.py'}
    (tmp_path / 'dataset/cv_examples.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in (
        ex('a', ['f', 't'], inst=True), ex('b', ['t']), ex('c', ['f'], cls='test_code'))))
    (tmp_path / 'dataset/cv_folds.json').write_text('{"k": 5, "projects": {"p": {"fold": 2}}}')
    (tmp_path / 'cand/candidates.jsonl').write_text(''.join(json.dumps(
        {'project': 'p', 'site_id': i, 'candidates': c, 'arity_key': None, 'pycg': 'project'}) + '\n'
        for i, c in (('a', {'f': ['name', 'pycg']}), ('b', {'f': ['class'], 't': ['class']}), ('c', {}), ('l', {}))))
    (tmp_path / 'cand/arity.json').write_text('{}')
    sites = {s['site_id']: s for s in evaluate.load_sites(tmp_path, tmp_path / 'cand')}
    assert set(sites) == {'a', 'b', 'l'}                          # test-code examples are not evaluated
    assert sites['l']['library'] and not sites['l']['labels'] and sites['l']['fold'] == 2
    assert sites['a']['groups'] == {'instantiation', 'several targets', 'a target outside test code'}
    assert sites['b']['groups'] == {'without instantiation', '>= 2 candidates', 'no name candidate',
                                    'pycg misses', 'targets only in test code'}
