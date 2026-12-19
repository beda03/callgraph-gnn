"""Ablations of the GNN (pipeline/ablate.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import ablate  # noqa: E402  # pyright: ignore[reportMissingImports]
import candidates  # noqa: E402  # pyright: ignore[reportMissingImports]
import evaluate  # noqa: E402  # pyright: ignore[reportMissingImports]
import features  # noqa: E402  # pyright: ignore[reportMissingImports]
import model  # noqa: E402  # pyright: ignore[reportMissingImports]
import train  # noqa: E402  # pyright: ignore[reportMissingImports]

N, P, S = len(features.NODE_FEATURES), len(features.PAIR_FEATURES), len(features.SITE_FEATURES)


def _project(name='p', seed=0, sites=4, nodes=6):
    rng = np.random.default_rng(seed)
    ptr = np.arange(0, 2 * sites + 1, 2)
    right = np.zeros(2 * sites, dtype=bool)
    right[::2] = True
    return model.ProjectData(
        name=name, site_ids=[f'cs_{i}' for i in range(sites)], node_ids=[f'n{i}' for i in range(nodes)],
        text=torch.tensor(rng.normal(size=(nodes, 8)), dtype=torch.float32),
        numbers=torch.tensor(rng.normal(size=(nodes, N)), dtype=torch.float32),
        edges={'CALLS': torch.tensor([[0, 1], [1, 2]]), 'INHERITS': torch.tensor([[3, 4], [4, 5]])},
        site_text=torch.tensor(rng.normal(size=(sites, 8)), dtype=torch.float32),
        site_features=torch.tensor(rng.normal(size=(sites, S)), dtype=torch.float32),
        caller=np.arange(sites) % nodes, ptr=ptr, candidates=np.arange(2 * sites) % nodes,
        pairs=rng.normal(size=(2 * sites, P)).astype(np.float16), right=right, kind=np.array(['main'] * sites))


def _inputs(p):
    """Every input column of a project by name."""
    out = {f'node {c}': p.numbers[:, i].tolist() for i, c in enumerate(features.NODE_FEATURES)}
    out |= {f'pair {c}': p.pairs[:, i].tolist() for i, c in enumerate(features.PAIR_FEATURES)}
    out |= {f'site {c}': p.site_features[:, i].tolist() for i, c in enumerate(features.SITE_FEATURES)}
    out |= {f'edges {t}': e.tolist() for t, e in p.edges.items()}
    return out | {'node text': p.text.tolist(), 'site text': p.site_text.tolist()}


GONE = {
    'no_pycg': {'pair from_pycg', 'site pycg_project', 'site pycg_outside', 'site pycg_unresolved', 'site pycg_unmatched'},
    'graph_only': {'node text', 'site text'},
    'no_inherits': {'edges INHERITS', 'node bases', 'node subclasses', 'pair in_superclass', 'pair in_subclass'},
}


@pytest.mark.parametrize('trial', ablate.TRIALS)
def test_a_trial_takes_away_its_inputs_and_nothing_else(trial):
    p = _project()
    before = _inputs(p)
    q = ablate.TRIALS[trial](p)
    after = _inputs(q)
    assert {c for c in before if after.get(c) != before[c]} == GONE[trial]
    assert all(not np.any(after[c]) for c in GONE[trial] if c in after)
    assert _inputs(p) == before                                   # the full project is not changed
    for same in ('site_ids', 'node_ids', 'caller', 'ptr', 'candidates', 'right', 'kind'):
        assert getattr(q, same) is getattr(p, same)


def test_every_input_that_names_pycg_is_gone():
    named = {f'pair {c}' for c in features.PAIR_FEATURES if 'pycg' in c} | {f'site {c}' for c in features.SITE_FEATURES if 'pycg' in c}
    assert named == GONE['no_pycg']


@pytest.mark.parametrize('trial', ablate.TRIALS)
def test_the_scores_do_not_depend_on_what_is_gone(trial):
    """Two projects that differ only in the inputs a trial removes get the same scores."""
    a, b = _project(seed=0), _project(seed=1)
    if trial == 'no_pycg':
        b = ablate.replace(a, pairs=a.pairs.copy(), site_features=b.site_features)
        b.pairs[:, features.PAIR_FEATURES.index('from_pycg')] += 5
    elif trial == 'graph_only':
        b = ablate.replace(a, text=b.text, site_text=b.site_text)
    else:
        b = ablate.replace(a, edges={**a.edges, 'INHERITS': torch.tensor([[0], [5]])})
    torch.manual_seed(1)
    net = model.Ranker(text=8, numbers=N, layers=2, dropout=0.0)

    def scores(p):
        return np.concatenate(model.probabilities(net, p, np.arange(4)))
    change = ablate.TRIALS[trial]
    assert not np.allclose(scores(a), scores(b))
    assert np.array_equal(scores(change(a)), scores(change(b)))


def test_settings_are_those_of_the_full_gnn(tmp_path):
    def tuned(lr):
        return {'setting': {'layers': 2, 'lr': lr, 'dropout': .5}, 'tried': []}
    (tmp_path / 'tuning.json').write_text(json.dumps({'text': [{'setting': {'layers': 0, 'lr': 9}}] * 2, 'gnn': [tuned(1), tuned(2)]}))
    assert [s['lr'] for s in ablate.chosen_settings(tmp_path, 2)] == [1, 2]
    with pytest.raises(AssertionError):
        ablate.chosen_settings(tmp_path, 5)


def test_verdict_goes_both_ways():
    assert ablate.verdict({'low': .001, 'high': .02}) == 'higher'
    assert ablate.verdict({'low': -.02, 'high': -.001}) == 'lower'
    assert ablate.verdict({'low': -.01, 'high': .02}) == 'no difference shown'


def _world(tmp_path, monkeypatch):
    """Five projects of four sites, one per fold, and step 4's files. Returns what ``fit`` was given."""
    names = [f'p{i}' for i in range(5)]
    full = {n: _project(n, seed=i) for i, n in enumerate(names)}
    fold_of = {n: i for i, n in enumerate(names)}
    sites = [{'project': n, 'site_id': f'cs_{i}', 'fold': fold_of[n], 'library': False, 'groups': {'a target outside test code'},
              'labels': {full[n].node_ids[full[n].candidates[2 * i]]}} for n in names for i in range(4)]
    models = tmp_path / 'models'
    models.mkdir()
    (models / 'tuning.json').write_text(json.dumps({'gnn': [
        {'setting': {'layers': 2, 'lr': .001 * (f + 1), 'dropout': .2}} for f in range(5)]}))
    for m in (*ablate.EARLIER, 'name', *ablate.TRIALS):           # never right
        with open(models / f'predictions-{m}.jsonl', 'w') as f:
            for s in sites:
                f.write(json.dumps({'project': s['project'], 'site_id': s['site_id'], 'fold': s['fold'], 'library': False,
                                    'ranked': ['n5'], 'confidence': .5, 'confidence_as_val': .5}) + '\n')
    made, seen = {}, []

    def create(work, name, params, inputs, seed):
        made.update(params, name=name, inputs=inputs)
        (tmp_path / 'out').mkdir()
        return tmp_path / 'out'
    fit = train.fit

    def spy(training, validation, setting, seed, top1):
        p = training[0]
        seen.append({'train': {p.name for p in training}, 'val': {p.name for p in validation}, 'lr': setting['lr'], 'seed': seed,
                     'no_text': not p.text.any(), 'inherits': 'INHERITS' in p.edges, 'pycg': bool(p.site_features.any()),
                     'threads': torch.get_num_threads(), 'first text': p.text[0, 0].item(), 'name': p.name})
        return fit(training, validation, setting, seed, top1)

    def load(work, cand, emb, device):
        return full if cand == models else {n: _project(n, seed=10 + i) for i, n in enumerate(names)}
    monkeypatch.setattr(evaluate, 'load_folds', lambda work: (fold_of, 5))
    monkeypatch.setattr(evaluate, 'load_sites', lambda work, cand: sites)
    monkeypatch.setattr(train, 'load', load)
    monkeypatch.setattr(train, 'fit', spy)
    monkeypatch.setattr(train, 'EPOCHS', 1)
    monkeypatch.setattr(ablate.runs, 'create', create)
    return names, full, sites, models, made, seen


def _run(tmp_path, models, *more):
    threads = torch.get_num_threads()
    try:
        assert ablate.main([x for a in ('work', 'candidates', 'embeddings', 'baselines', 'models')
                            for x in (f'--{a}', str(tmp_path / 'work' if a == 'work' else models))] + [*more]) == 0
    finally:
        torch.set_num_threads(threads)
    return json.loads((tmp_path / 'out' / 'report.json').read_text())


def _check_differences(r):
    top1 = {m: g['all']['top1'] for m, g in r['methods'].items()}
    for name, d in r['differences'].items():                             # "a - b" is a minus b
        one, other = name.split(' - ')
        assert d['all']['difference'] == pytest.approx(top1[one] - top1[other])
    return top1


def test_the_whole_run(tmp_path, monkeypatch):
    """A model never trains on or selects with its test project, uses one thread and the rotation's
    setting, and every trial gets its own changed inputs."""
    names, _, sites, models, made, seen = _world(tmp_path, monkeypatch)
    averaged, average = [], train.average
    monkeypatch.setattr(train, 'average', lambda several: averaged.append(len(several)) or average(several))
    r = _run(tmp_path, models)
    assert averaged == [len(train.SEEDS)] * 15
    assert len(seen) == 3 * 5 * 3 and made['threads'] == 1 and {x['threads'] for x in seen} == {1}
    assert made['name'] == 'step6-ablations' and made['trials'] == list(ablate.TRIALS)
    for i, x in enumerate(seen):
        trial, rotation, seed = list(ablate.TRIALS)[i // 15], i // 3 % 5, train.SEEDS[i % 3]
        assert (x['seed'], x['val']) == (seed, {names[(rotation + 1) % 5]})
        assert x['lr'] == pytest.approx(.001 * (rotation + 1))
        assert x['train'] == set(names) - {names[rotation]} - x['val']
        assert (x['no_text'], x['inherits'], x['pycg']) == (trial == 'graph_only', trial != 'no_inherits', trial != 'no_pycg')
    assert set(r['methods']) == {*ablate.TRIALS, *ablate.EARLIER} and r['n'] == 20
    assert set(r['differences']) == {'no_pycg - gnn', 'no_pycg - pycg+name', 'graph_only - gnn', 'graph_only - pycg+name',
                                     'no_inherits - gnn', 'no_inherits - pycg+name', 'graph_only - text'}
    top1 = _check_differences(r)
    assert top1['gnn'] == 0 < max(top1[t] for t in ablate.TRIALS)
    for t in ablate.TRIALS:
        lines = [json.loads(x) for x in open(tmp_path / 'out' / f'predictions-{t}.jsonl')]
        assert len(lines) == 20 and all(len(x['ranked']) == 2 for x in lines)
        assert top1[t] == sum(x['ranked'][0] in s['labels'] for x, s in zip(lines, sites)) / 20


def test_the_extra_run(tmp_path, monkeypatch):
    """pycg_free trains on candidates of its own, control on the full inputs; the first trials are
    read from their run, and (d) is compared with pycg_free alone."""
    _, _, _, models, made, seen = _world(tmp_path, monkeypatch)
    written = []
    monkeypatch.setattr(ablate, 'without_pycg', lambda work, cand, out: written.append((cand, out)))
    loads, load = [], train.load
    monkeypatch.setattr(train, 'load', lambda work, cand, *a: loads.append(cand) or load(work, cand, *a))
    r = _run(tmp_path, models, '--first', str(models))
    own = tmp_path / 'out' / 'candidates-pycg_free'
    assert written == [(models, own)] and loads == [models, own]
    assert made['name'] == 'step6-ablations-extra' and made['trials'] == ['pycg_free', 'control'] and made['threads'] == 1
    assert {f'{t} predictions' for t in (*ablate.TRIALS, *ablate.EARLIER, 'name')} <= set(made['inputs'])
    assert [x['pycg'] for x in seen] == [False] * 15 + [True] * 15
    assert all(x['inherits'] and not x['no_text'] for x in seen)
    for i, x in enumerate(seen):                                  # which candidates' data each trial trained on
        n = int(x['name'][1:])
        assert x['first text'] == _project(seed=10 + n if i < 15 else n).text[0, 0].item()
    against = {b: {n.split(' - ')[0] for n in r['differences'] if n.endswith(f' - {b}')} for b in ('gnn', 'pycg+name', 'name', 'control')}
    trials = {*ablate.TRIALS, 'pycg_free'}
    assert against == {'gnn': trials | {'control'}, 'pycg+name': {'pycg_free'}, 'name': {'pycg_free'}, 'control': trials}
    assert len(r['differences']) == 11
    top1 = _check_differences(r)
    assert top1['control'] > 0 and set(r['effects']) == trials
    assert 'trial - control exclude 0' in (tmp_path / 'out' / 'report.md').read_text()


def test_an_effect_needs_all_three_conditions():
    def d(low, value, high):
        x = {'low': low, 'difference': value, 'high': high}
        return {'all': {**x, 'verdict': ablate.verdict(x)}}
    down, up, unclear = d(-.03, -.02, -.01), d(.01, .02, .03), d(-.02, -.01, .01)
    r = ablate.effects({
        'control - gnn': d(-.01, -.005, .01),
        'a - gnn': down, 'a - control': down,
        'b - gnn': up, 'b - control': up,
        'c - gnn': unclear, 'c - control': down,                  # 1. not shown against step 4's gnn
        'd - gnn': d(-.006, -.004, -.001), 'd - control': down,   # 2. smaller than the control's
        'e - gnn': down, 'e - control': unclear})                 # 3. not shown against the control
    assert r == {'a': {'all': True}, 'b': {'all': True}, 'c': {'all': False}, 'd': {'all': False}, 'e': {'all': False}}


def test_candidates_had_pycg_never_run(tmp_path):
    """Only-PyCG candidates go; the others keep their other sources; an empty list gets the arity rule."""
    def fn(i, name, line, positional):
        return {'id': i, 'type': 'FUNCTION', 'name': name, 'path': 'm.py', 'language': 'python', 'line_start': line,
                'line_end': line, 'arity': {'min_positional': positional, 'max_positional': positional, 'has_varargs': False,
                                            'has_varkw': False, 'keyword_names': [], 'required_keyword_only': []}}

    def site(i, name):
        return {'id': i, 'callee_name': name, 'n_args': 1, 'kwarg_names': [], 'has_star_args': False, 'has_star_kwargs': False,
                'path': 'm.py', 'line': 9, 'col': 0, 'end_line': 9, 'end_col': 4}
    graph = {'nodes': [fn('go', 'go', 1, 1), fn('one', 'one', 2, 1), fn('two', 'two', 3, 2),
                       {**fn('js', 'go', 4, 1), 'language': 'javascript'}], 'edges': [],
             'call_sites': [site('s1', 'go'), site('s2', 'alias'), site('s3', 'left out')]}
    (tmp_path / 'data' / 'p').mkdir(parents=True)
    (tmp_path / 'data' / 'p' / 'graph.json').write_text(json.dumps(graph))
    candidates.save(tmp_path / 'run', [
        {'project': 'p', 'site_id': 's1', 'candidates': {'go': ['name', 'pycg'], 'two': ['pycg']}, 'arity_key': None, 'pycg': 'project'},
        {'project': 'p', 'site_id': 's2', 'candidates': {'two': ['pycg']}, 'arity_key': None, 'pycg': 'project'}], {'p': {}})
    ablate.without_pycg(tmp_path, tmp_path / 'run', tmp_path / 'new')
    rows, arity = candidates.load_rows(tmp_path / 'new')
    assert [(r['site_id'], r['candidates'], r['pycg']) for r in rows] == [('s1', {'go': ['name']}, 'unmatched'), ('s2', {}, 'unmatched')]
    assert arity['p'][rows[1]['arity_key']] == ['go', 'one']
