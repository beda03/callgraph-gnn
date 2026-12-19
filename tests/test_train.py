"""The models and their training protocol (pipeline/model.py, train.py)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import features  # noqa: E402  # pyright: ignore[reportMissingImports]
import model  # noqa: E402  # pyright: ignore[reportMissingImports]
import train  # noqa: E402  # pyright: ignore[reportMissingImports]

P, S = len(features.PAIR_FEATURES), len(features.SITE_FEATURES)


def _project(name='p', kinds=('main', 'main', 'library', 'test_code'), counts=(2, 3, 2, 1),
             gold=(1, 2, None, 0), seed=0, nodes=6):
    """Random inputs; ``gold``: the right candidate's place per site (None: none of them)."""
    rng = np.random.default_rng(seed)
    ptr = np.concatenate([[0], np.cumsum(counts)])
    right = np.zeros(ptr[-1], dtype=bool)
    for i, g in enumerate(gold):
        if g is not None:
            right[ptr[i] + g] = True
    n = len(kinds)
    return model.ProjectData(
        name=name, site_ids=[f'cs_{i}' for i in range(n)], node_ids=[f'n{i}' for i in range(nodes)],
        text=torch.tensor(rng.normal(size=(nodes, 8)), dtype=torch.float32),
        numbers=torch.tensor(rng.normal(size=(nodes, 5)), dtype=torch.float32),
        edges={'CALLS': torch.tensor([[0, 1], [1, 2]]), 'INHERITS': torch.tensor([[3], [4]])},
        site_text=torch.tensor(rng.normal(size=(n, 8)), dtype=torch.float32),
        site_features=torch.tensor(rng.normal(size=(n, S)), dtype=torch.float32),
        caller=rng.integers(nodes, size=n), ptr=ptr, candidates=rng.integers(nodes, size=ptr[-1]),
        pairs=rng.normal(size=(ptr[-1], P)).astype(np.float16), right=right, kind=np.array(kinds))


def _net(layers, seed=1):
    torch.manual_seed(seed)
    return model.Ranker(text=8, numbers=5, layers=layers, dropout=0.0).eval()


# ── loss ──────────────────────────────────────────────────────────────────

def _loss(scores, none, p, sites, shift=None):
    b = model.batch(p, np.array(sites))
    if shift is not None:
        b.shift = torch.tensor(shift)
    return model.listwise_loss(torch.tensor(scores), torch.tensor(none), b).item()


def test_listwise_loss_by_hand():
    p = _project()
    a, b, none = 1.0, 2.0, 0.5                       # site 0 (main): the second of two is right
    total = math.log(math.exp(a) + math.exp(b) + math.exp(none))
    assert _loss([a, b], [none], p, [0]) == pytest.approx(total - b)
    # library site: "none of them" is right
    assert _loss([a, b], [none], p, [2]) == pytest.approx(total - none)
    # test code: one candidate and no "none" option, so nothing to learn
    assert _loss([a], [none], p, [3]) == pytest.approx(0)
    # mean over sites
    assert _loss([a, b, a, b], [none, none], p, [0, 2]) == pytest.approx(total - (b + none) / 2)


def test_a_sampled_candidate_counts_for_those_it_stands_for():
    p = _project()                                   # the wrong one stands for e^0.7 candidates
    total = math.log(math.exp(1 + .7) + math.exp(2) + math.exp(.5))
    assert _loss([1., 2.], [.5], p, [0], shift=[.7, 0.]) == pytest.approx(total - 2)


def test_several_right_candidates_share_the_probability():
    p = _project()
    p.right[:2] = True
    total = math.log(math.exp(1) + math.exp(2) + math.exp(.5))
    assert _loss([1., 2.], [.5], p, [0]) == pytest.approx(total - math.log(math.exp(1) + math.exp(2)))


def test_a_site_whose_target_is_no_candidate():
    p = _project(gold=(None, 2, None, None))
    total = math.log(math.exp(1) + math.exp(2) + math.exp(.5))
    assert _loss([1., 2.], [.5], p, [0]) == pytest.approx(total - .5)     # src: "none" is right
    assert p.trainable().tolist() == [0, 1, 2]                            # test code: skipped


def test_sampled_candidates_keep_the_right_ones_and_stand_for_the_rest():
    p = _project(kinds=('main',), counts=(1000,), gold=(77,), nodes=1000)
    p.candidates = np.arange(1000)
    b = model.batch(p, np.array([0]), limit=64, rng=np.random.default_rng(0))
    assert len(b.candidates) == 64 == len(set(b.candidates.tolist()))
    assert b.candidates[b.right].tolist() == [77]
    assert b.shift[b.right].tolist() == [0] and b.shift[~b.right].tolist() == pytest.approx([math.log(999 / 63)] * 63)
    assert torch.equal(b.pairs, torch.tensor(p.pairs[b.candidates.numpy()], dtype=torch.float32))
    everything = model.batch(p, np.array([0]))
    assert len(everything.candidates) == 1000 and not everything.shift.any()


# ── models ────────────────────────────────────────────────────────────────

def test_only_the_gnn_sees_the_edges():
    p, q = _project(), _project()
    q.edges = {'CALLS': torch.tensor([[2, 5, 0], [0, 1, 4]])}
    for layers, same in ((0, True), (2, False)):
        net = _net(layers)
        a, b = (model.probabilities(net, x, np.arange(4)) for x in (p, q))
        assert all(np.allclose(u, v) for u, v in zip(a, b)) == same


def test_edge_types_and_directions_have_their_own_weights():
    net, p = _net(2), _project()
    base = net.nodes(p)
    for edges in ({'CALLS': p.edges['CALLS'].flip(0), 'INHERITS': p.edges['INHERITS']},
                  {'IMPORTS': p.edges['CALLS'], 'INHERITS': p.edges['INHERITS']}):
        q = _project()
        q.edges = edges
        assert not torch.allclose(base, net.nodes(q))


def test_messages_go_both_ways_along_an_edge():
    net = _net(1)
    p = _project()
    p.edges = {'CALLS': torch.tensor([[0], [1]])}
    base = net.nodes(p)
    for changed, hears in ((0, 1), (1, 0)):
        q = _project()
        q.edges = p.edges
        q.text[changed] = -q.text[changed]
        moved = (net.nodes(q) - base).abs().sum(1) > 1e-6
        assert set(moved.nonzero().ravel().tolist()) == {changed, hears}


def test_no_dropout_when_predicting():
    net = model.Ranker(text=8, numbers=5, layers=2, dropout=.5).train()
    a, b = (model.probabilities(net, _project(), np.arange(4)) for _ in range(2))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_the_labels_do_not_reach_the_scores():
    p, q = _project(), _project(gold=(0, 0, 1, None))
    q.kind = np.array(['library', 'test_code', 'main', 'main'])
    a, b = (model.probabilities(_net(2), x, np.arange(4)) for x in (p, q))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_probabilities_leave_room_for_none_and_do_not_depend_on_the_batch():
    p, net = _project(), _net(2)
    together = model.probabilities(net, p, np.arange(4))
    assert [len(x) for x in together] == [2, 3, 2, 1]
    assert all(0 < x.sum() < 1 for x in together)
    alone = [model.probabilities(net, p, np.array([i]))[0] for i in range(4)]
    small = model.probabilities(net, p, np.arange(4), budget=3)
    for a, b, c in zip(together, alone, small):
        assert a == pytest.approx(b, abs=1e-6) and a == pytest.approx(c, abs=1e-6)


def test_training_learns_a_simple_rule():
    """The right candidate is the one whose first pair feature is 1."""
    rng = np.random.default_rng(3)
    made = []
    for name in 'abc':
        gold = rng.integers(3, size=1500)
        p = _project(name, ('main',) * 1500, (3,) * 1500, gold, seed=ord(name))
        p.pairs[:, 0] = p.right
        made.append(p)
    _, history = train.fit(made[:2], made[2:], {'layers': 0, 'lr': 1e-2, 'dropout': 0.0}, seed=13,
                           top1=lambda probs: (np.mean([x.argmax() == g for x, g in
                                                        zip(probs['c'].values(), gold)]), 0))
    assert max(h['top1'] for h in history) > .95


def test_the_best_epoch_is_kept_and_training_stops_after_the_patience():
    p, seen = _project(), []

    def top1(probs):
        seen.append(probs)
        return {1: .9}.get(len(seen) - 1, .1), 0                    # the second epoch is the best
    net, history = train.fit([p], [p], {'layers': 2, 'lr': 1e-2, 'dropout': 0.0}, seed=13, top1=top1)
    assert len(history) == 1 + 1 + train.PATIENCE
    now = train.predict(net, [p], library=False)
    assert all(np.allclose(now['p'][i], seen[1]['p'][i], atol=1e-6) for i in now['p'])
    assert not all(np.allclose(now['p'][i], seen[-1]['p'][i], atol=1e-6) for i in now['p'])


def test_only_src_sites_are_predicted():
    p, net = _project(), _net(0)
    assert set(train.predict(net, [p])['p']) == {'cs_0', 'cs_1', 'cs_2'}
    assert set(train.predict(net, [p], library=False)['p']) == {'cs_0', 'cs_1'}


def test_load_joins_inputs_and_labels(tmp_path):
    work, cand, emb = tmp_path / 'work', tmp_path / 'cand', tmp_path / 'emb'
    for d in (work / 'data' / 'p', work / 'dataset', cand, emb):
        d.mkdir(parents=True)
    arity = {'min_positional': 0, 'max_positional': 0, 'has_varargs': False, 'has_varkw': False,
             'keyword_names': [], 'required_keyword_only': []}
    nodes = [{'id': 'file', 'type': 'FILE', 'name': 'm.py', 'path': 'm.py', 'language': 'python'}]
    nodes += [{'id': i, 'type': 'FUNCTION', 'name': i, 'path': 'm.py', 'language': 'python', 'line_start': k,
               'line_end': k, 'qualname': i, 'arity': arity} for k, i in enumerate('fg', 1)]
    names = ['main', 'resolved', 'test', 'lib']
    call = {'path': 'm.py', 'caller': 'file', 'line': 1, 'col': 0, 'end_line': 1, 'end_col': 1, 'n_args': 0,
            'kwarg_names': [], 'has_star_args': False, 'has_star_kwargs': False}
    (work / 'data' / 'p' / 'graph.json').write_text(json.dumps(
        {'nodes': nodes, 'edges': [], 'call_sites': [{'id': i, **call} for i in names]}))
    (work / 'dataset' / 'cv_examples.jsonl').write_text(''.join(json.dumps(
        {'project': 'p', 'site_id': i, 'site_class': c, 'labels': [y]}) + '\n'
        for i, c, y in (('main', 'main', 'g'), ('resolved', 'resolved_edge', 'f'), ('test', 'test_code', 'f'))))
    (cand / 'candidates.jsonl').write_text(''.join(json.dumps(
        {'project': 'p', 'site_id': i, 'candidates': {'f': ['name'], 'g': ['pycg']}, 'arity_key': None,
         'pycg': 'project'}) + '\n' for i in names))
    (cand / 'arity.json').write_text('{"p": {}}')
    np.save(emb / 'embeddings.npy', np.arange(7, dtype=np.float16)[:, None])
    (emb / 'rows.json').write_text(json.dumps({'p': {
        'nodes': {'g': 0, 'f': 1, 'file': 2}, 'sites': {'lib': 3, 'test': 4, 'main': 5, 'resolved': 6}}}))
    p = train.load(work, cand, emb, 'cpu')['p']
    assert p.site_ids == ['main', 'test', 'lib'] and p.kind.tolist() == ['main', 'test_code', 'library']
    assert p.text.ravel().tolist() == [2, 1, 0] and p.site_text.ravel().tolist() == [5, 4, 3]
    assert [[p.node_ids[i] for i in p.candidates[a:b][p.right[a:b]]] for a, b in zip(p.ptr, p.ptr[1:])] == [
        ['g'], ['f'], []]


# ── protocol ──────────────────────────────────────────────────────────────

def test_ranking_and_confidence():
    p = _project()
    probs = {i: x for i, x in zip(p.site_ids, [np.array([.2, .5]), np.array([.3, .1, .3]), np.array([.1, .1]),
                                               np.array([.9])])}
    p.candidates = np.array([4, 1, 0, 1, 2, 5, 3, 0])
    got = train.predictions({'p': p}, {'p': probs})
    assert got['p', 'cs_0'] == {'ranked': ['n1', 'n4'], 'confidence': .5}
    assert got['p', 'cs_1'] == {'ranked': ['n0', 'n2', 'n1'], 'confidence': .3}       # tie: the order of the candidates
    assert got['p', 'cs_2'] == {'ranked': ['n5'], 'confidence': .1}                   # library: the answer only


def test_no_candidate_is_an_abstention():
    p = _project(kinds=('main',), counts=(0,), gold=(None,))
    assert train.predictions({'p': p}, {'p': {'cs_0': np.array([])}})['p', 'cs_0'] == {'ranked': [], 'confidence': None}


def test_seeds_are_averaged():
    a, b = {'p': {'s': np.array([.2, .6])}}, {'p': {'s': np.array([.6, .0])}}
    assert train.average([a, b])['p']['s'] == pytest.approx([.4, .3])


def test_best_takes_top1_then_mrr_then_the_first():
    assert train.best([(.5, .9), (.6, .1), (.6, .2), (.6, .2)]) == 2


def test_tuning_gets_no_test_project(monkeypatch):
    data = {n: _project(n) for n in 'abcde'}
    fold_of = {n: i for i, n in enumerate('abcde')}
    seen = []

    def fit(training, validation, setting, seed, top1):
        seen.append(({p.name for p in training}, {p.name for p in validation}))
        return None, [{'top1': setting['lr'], 'mrr': 0, 'epoch': 0}]
    monkeypatch.setattr(train, 'fit', fit)
    chosen = train.tune(data, fold_of, 5, rotation=1, layers=0, top1=None)
    assert seen == [({'a', 'd', 'e'}, {'c'})] * len(train.GRID)               # b is the test fold
    assert chosen['setting'] == {'layers': 0, **train.GRID[0]}


def test_verdict():
    def d(low):
        return {'low': low}
    assert train.verdict(d(.01), d(.01)) == 'better'
    assert train.verdict(d(.01), d(.0)) == 'better only through test fakes'
    assert train.verdict(d(-.01), d(.01)) == 'no difference shown'


def test_saved_baselines_are_read_per_rotation(tmp_path):
    (tmp_path / 'predictions-pycg.jsonl').write_text(
        '{"project": "p", "site_id": "s", "fold": 2, "ranked": ["x"], "confidence": 0.7, "confidence_as_val": 0.4}\n')
    read = train.saved(tmp_path, 'pycg', k=5)
    assert read(2) == {('p', 's'): {'ranked': ['x'], 'confidence': .7}}       # rotation 2 tests fold 2
    assert read(1) == {('p', 's'): {'ranked': ['x'], 'confidence': .4}}       # rotation 1 validates on it
    assert read(0) == {}


def test_saved_model_predictions_keep_the_answer_of_each_rotation(tmp_path):
    """The model that validates on a fold is not the one that tests it: it may answer differently."""
    site = {'project': 'p', 'site_id': 's', 'fold': 2, 'library': False}
    preds = [{} for _ in range(5)]
    preds[2] = {('p', 's'): {'ranked': ['x', 'y'], 'confidence': .7}}
    preds[1] = {('p', 's'): {'ranked': ['y', 'x'], 'confidence': .4}}
    train.save(tmp_path, 'gnn', [site], preds, k=5)
    read = train.saved(tmp_path, 'gnn', k=5)
    assert read(2) == preds[2] and read(1) == {('p', 's'): {'ranked': ['y'], 'confidence': .4}}
