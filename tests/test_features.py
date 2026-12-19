"""Model inputs (pipeline/features.py, embed.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import embed  # noqa: E402  # pyright: ignore[reportMissingImports]
import features  # noqa: E402  # pyright: ignore[reportMissingImports]

RUNTIME = {'labels', 'label_qualnames', 'polymorphic', 'instantiation', 'observations', 'ltb_correct',
           'runtime_callees', 'runtime_callee_qualnames', 'label_kind', 'instantiated_classes'}
LTB_ANSWER = {'status', 'target', 'rule', 'ltb_status', 'ltb_target', 'mask_call_site'}

SOURCE = '''\
import x
LIMIT = 3
class Base:
    size = 1
    @deco
    def go(self, a):
        return a
class Child(Base):
    def go(self, a, b=1):
        def inner():
            self.go(é, "ş"); x.go(1)
        return inner
def go():
    pass
'''


def _arity(lo, hi):
    return {'min_positional': lo, 'max_positional': hi, 'has_varargs': False, 'has_varkw': False,
            'keyword_names': [], 'required_keyword_only': []}


def _node(i, type_, name, start, end, qualname=None, decorated=None, **kw):
    return {'id': i, 'type': type_, 'name': name, 'path': 'm.py', 'language': 'python', 'line_start': start,
            'line_end': end, 'decorated_line_start': decorated or start, 'qualname': qualname or name, **kw}


def _site(i, line, col, end_col, n_args, caller, name='go'):
    return {'id': i, 'path': 'm.py', 'caller': caller, 'line': line, 'col': col, 'end_line': line,
            'end_col': end_col, 'callee_name': name, 'n_args': n_args, 'kwarg_names': [],
            'has_star_args': False, 'has_star_kwargs': False,
            'status': 'resolved', 'target': 'child_go', 'rule': 'self', 'text': 'cut off'}


@pytest.fixture
def graph():
    inner = SOURCE.split('\n')[10].encode()
    semi = inner.index(b';')
    return {
        'nodes': [
            {'id': 'file', 'type': 'FILE', 'name': 'm.py', 'path': 'm.py', 'language': 'python'},
            {'id': 'readme', 'type': 'FILE', 'name': 'README', 'path': 'README', 'language': 'text'},
            _node('base', 'CLASS', 'Base', 3, 7),
            _node('base_go', 'METHOD', 'go', 6, 7, 'Base.go', decorated=5, arity=_arity(1, 1)),
            _node('child', 'CLASS', 'Child', 8, 12),
            _node('child_go', 'METHOD', 'go', 9, 12, 'Child.go', arity=_arity(1, 2)),
            _node('inner', 'FUNCTION', 'inner', 10, 11, 'Child.go.<locals>.inner', arity=_arity(0, 0)),
            _node('free_go', 'FUNCTION', 'go', 13, 14, arity=_arity(0, 0)),
            {'id': 'js', 'type': 'FUNCTION', 'name': 'go', 'path': 'a.js', 'language': 'javascript', 'line_start': 1},
            {'id': 'external_x.go', 'type': 'EXTERNAL', 'name': 'go', 'qualifier': 'x', 'external': True},
            {'id': 'external_js', 'type': 'EXTERNAL', 'name': 'alert', 'qualifier': None, 'external': True},
        ],
        'edges': [
            {'source': 'file', 'target': 'inner', 'type': 'CONTAINS'},
            {'source': 'base', 'target': 'base_go', 'type': 'CLASS_CONTAINS'},
            {'source': 'child', 'target': 'child_go', 'type': 'CLASS_CONTAINS'},
            {'source': 'child', 'target': 'base', 'type': 'INHERITS'},
            {'source': 'inner', 'target': 'child_go', 'type': 'CALLS', 'call_site': 'cs_1'},
            {'source': 'inner', 'target': 'external_x.go', 'type': 'CALLS', 'call_site': 'cs_2'},
            {'source': 'js', 'target': 'external_js', 'type': 'CALLS', 'call_site': 'cs_9'},
        ],
        'call_sites': [_site('cs_1', 11, 12, semi, 2, 'inner'), _site('cs_2', 11, semi + 2, len(inner), 1, 'inner')],
    }


@pytest.fixture
def repo(tmp_path):
    (tmp_path / 'm.py').write_bytes(SOURCE.replace('\n', '\r\n').encode())
    return tmp_path


def _column(x, names, name):
    return x[:, names.index(name)].tolist()


# ── no runtime information ────────────────────────────────────────────────

def test_only_listed_site_fields_are_kept(graph):
    assert not set(features.SITE_FIELDS) & (RUNTIME | LTB_ANSWER)
    pg = features.ProjectGraph(graph)
    assert all(set(s) == set(features.SITE_FIELDS) for s in pg.sites.values())


def test_names_of_the_features_hold_no_runtime_field():
    names = features.NODE_FEATURES + features.PAIR_FEATURES + features.SITE_FEATURES
    assert not set(names) & (RUNTIME | LTB_ANSWER)
    assert len(set(names)) == len(names)


def _work(tmp_path, graph, with_runtime_files):
    work, run = tmp_path / f'work{with_runtime_files}', tmp_path / f'cand{with_runtime_files}'
    (work / 'data' / 'p').mkdir(parents=True)
    (work / 'repos' / 'p').mkdir(parents=True)
    run.mkdir()
    (work / 'repos' / 'p' / 'm.py').write_text(SOURCE)
    (work / 'data' / 'p' / 'graph.json').write_text(json.dumps(graph))
    rows = [{'project': 'p', 'site_id': 'cs_1', 'candidates': {'child_go': ['name', 'pycg'], 'free_go': ['name']},
             'arity_key': None, 'pycg': 'project'},
            {'project': 'p', 'site_id': 'cs_2', 'candidates': {}, 'arity_key': 'K', 'pycg': 'outside'}]
    (run / 'candidates.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (run / 'arity.json').write_text(json.dumps({'p': {'K': ['base_go', 'child_go']}}))
    if with_runtime_files:
        (work / 'dataset').mkdir()
        for f in (work / 'data' / 'p' / 'labels.jsonl', work / 'data' / 'p' / 'runtime_edges.jsonl',
                  work / 'dataset' / 'cv_examples.jsonl'):
            f.write_text('not json: reading this would fail')
    return work, run


def test_the_features_need_no_runtime_file_and_do_not_read_one(tmp_path, graph):
    got = []
    for with_files in (False, True):
        work, run = _work(tmp_path, graph, with_files)
        (p,) = features.projects(work, run)
        texts = features.project_texts(work, p)
        got.append((p.graph.node_features().tolist(), [x.tolist() for s in p.sites for x in s.arrays()], texts))
    assert got[0] == got[1]


def test_the_answer_of_ltb_changes_nothing_but_the_calls_edges(graph):
    before = features.ProjectGraph(graph)
    for s in graph['call_sites']:
        s |= {'status': 'external', 'target': 'zzz', 'rule': None}
    after = features.ProjectGraph(graph)
    assert before.sites == after.sites


# ── graph and numbers ─────────────────────────────────────────────────────

def test_graph_keeps_python_and_the_externals_python_calls(graph):
    pg = features.ProjectGraph(graph)
    assert set(pg.ids) == {'file', 'base', 'base_go', 'child', 'child_go', 'inner', 'free_go', 'external_x.go'}
    assert pg.edges['CALLS'].shape == (2, 2)
    assert pg.call_sites == ['cs_1', 'cs_2']


def test_an_id_written_twice_is_one_node(graph):
    graph['nodes'].append({'id': 'external_x.go', 'type': 'EXTERNAL', 'name': '$', 'qualifier': None})
    pg = features.ProjectGraph(graph)
    assert len(pg.ids) == len(set(pg.ids)) == len(pg.node_features()) == 8


def test_node_features(graph):
    pg = features.ProjectGraph(graph)
    x = pg.node_features()
    assert x.shape == (8, len(features.NODE_FEATURES))
    at = {i: dict(zip(features.NODE_FEATURES, row)) for i, row in zip(pg.ids, x.tolist())}
    log = lambda n: pytest.approx(np.log1p(n))  # noqa: E731
    assert at['file']['FILE'] == at['child_go']['METHOD'] == at['external_x.go']['EXTERNAL'] == 1
    assert all(sum(a[k] for k in features.KINDS) == 1 for a in at.values())
    assert at['child_go']['min_positional'] == log(1) and at['child_go']['max_positional'] == log(2)
    assert at['child_go']['in_class'] == 1 and at['child_go']['bases'] == log(1) and at['child_go']['subclasses'] == 0
    assert at['base']['in_class'] == 0 and at['base']['subclasses'] == log(1)
    assert at['inner']['in_class'] == 1            # by position: the graph ties it to the file only
    assert at['free_go']['in_class'] == 0
    assert at['inner']['fan_out'] == log(2) and at['child_go']['fan_in'] == log(1)


def test_fan_in_and_out_are_counted_after_masking(graph):
    pg = features.ProjectGraph(graph)
    keep = np.array([s != 'cs_1' for s in pg.call_sites])
    x = pg.node_features(keep)
    i, j = pg.index['child_go'], pg.index['inner']
    assert x[i, features.NODE_FEATURES.index('fan_in')] == 0
    assert x[j, features.NODE_FEATURES.index('fan_out')] == pytest.approx(np.log(2))
    other = [k for k, n in enumerate(features.NODE_FEATURES) if not n.startswith('fan_')]
    assert (x[:, other] == pg.node_features()[:, other]).all()


def test_pair_features(graph):
    pg = features.ProjectGraph(graph)
    row = {'site_id': 'cs_1', 'arity_key': None, 'pycg': 'project', 'candidates': {
        'base_go': ['name'], 'child_go': ['name', 'pycg'], 'free_go': ['name']}}
    s = pg.site(row, {})
    assert [pg.ids[i] for i in s.candidates] == ['base_go', 'child_go', 'free_go']
    assert pg.ids[s.caller] == 'inner'
    col = lambda n: _column(s.pairs, features.PAIR_FEATURES, n)  # noqa: E731
    assert col('from_name') == [1, 1, 1] and col('from_pycg') == [0, 1, 0] and col('from_arity') == [0, 0, 0]
    assert col('accepts_arguments') == [0, 1, 0]       # go(a, b): two arguments
    assert col('same_class') == [0, 1, 0] and col('in_superclass') == [1, 0, 0] and col('in_subclass') == [0, 0, 0]
    assert dict(zip(features.SITE_FEATURES, s.site.tolist())) == {
        'pycg_project': 1, 'pycg_outside': 0, 'pycg_unresolved': 0, 'pycg_unmatched': 0}


def test_arity_candidates_come_from_the_shared_table(graph):
    pg = features.ProjectGraph(graph)
    s = pg.site({'site_id': 'cs_2', 'arity_key': 'K', 'pycg': 'outside', 'candidates': {}}, {'K': ['base_go']})
    assert [pg.ids[i] for i in s.candidates] == ['base_go']
    assert _column(s.pairs, features.PAIR_FEATURES, 'from_arity') == [1]


def test_subclass_relation(graph):
    graph['call_sites'][0]['caller'] = 'base_go'
    pg = features.ProjectGraph(graph)
    s = pg.site({'site_id': 'cs_1', 'arity_key': None, 'pycg': 'project', 'candidates': {'child_go': ['name']}}, {})
    assert _column(s.pairs, features.PAIR_FEATURES, 'in_subclass') == [1]


def _relation(classes, inherits, caller, of):
    """Relation flags of function ``of`` for a call in ``caller``; a class = (id, first line, last line)."""
    nodes = [{'id': 'file', 'type': 'FILE', 'name': 'm.py', 'path': 'm.py', 'language': 'python'}]
    for i, a, b in classes:
        nodes += [_node(i, 'CLASS', i, a, b), _node(f'{i}.f', 'METHOD', 'f', b, b, arity=_arity(0, 0))]
    edges = [{'source': a, 'target': b, 'type': 'INHERITS'} for a, b in inherits]
    pg = features.ProjectGraph({'nodes': nodes, 'edges': edges, 'call_sites': [_site('cs', 1, 0, 1, 0, caller)]})
    s = pg.site({'site_id': 'cs', 'arity_key': None, 'pycg': 'project', 'candidates': {of: ['name']}}, {})
    first = features.PAIR_FEATURES.index('same_class')
    return s.pairs[0, first:first + 3].tolist()


def test_import_proximity_is_the_rule_of_the_baselines():
    def file(i):
        return {'id': i, 'type': 'FILE', 'name': i, 'path': i, 'language': 'python'}

    def method(i, path, type_='FUNCTION'):
        return {**_node(i, type_, 'f', 1, 2, arity=_arity(0, 0)), 'path': path}
    nodes = [file(f) for f in ('a.py', 'b.py', 'c.py', 'd.py', 'm.py')]
    nodes += [method('here', 'm.py'), method('named', 'a.py'), method('beside', 'a.py'), method('two', 'b.py'),
              method('three', 'c.py'), method('far', 'd.py')]
    edges = [{'source': a, 'target': b, 'type': 'IMPORTS'}
             for a, b in (('m.py', 'named'), ('a.py', 'b.py'), ('b.py', 'c.py'))]
    pg = features.ProjectGraph({'nodes': nodes, 'edges': edges, 'call_sites': [_site('cs', 1, 0, 1, 0, 'here')]})
    ids = ['here', 'named', 'beside', 'two', 'three', 'far']
    s = pg.site({'site_id': 'cs', 'arity_key': None, 'pycg': 'project', 'candidates': {i: ['name'] for i in ids}}, {})
    assert _column(s.pairs, features.PAIR_FEATURES, 'same_file') == [1, 0, 0, 0, 0, 0]
    assert _column(s.pairs, features.PAIR_FEATURES, 'imported_by_name') == [0, 1, 0, 0, 0, 0]
    assert _column(s.pairs, features.PAIR_FEATURES, 'import_steps') == pytest.approx(np.log1p([0, 0, 1, 2, 3, 0]))
    assert _column(s.pairs, features.PAIR_FEATURES, 'not_imported') == [0, 0, 0, 0, 0, 1]


def test_class_edges_come_from_the_line_ranges(graph):
    graph['edges'] = [e for e in graph['edges'] if e['type'] != 'CLASS_CONTAINS']
    graph['edges'].append({'source': 'base', 'target': 'child_go', 'type': 'CLASS_CONTAINS'})      # wrong in LTB
    pg = features.ProjectGraph(graph)
    assert {(pg.ids[a], pg.ids[b]) for a, b in pg.edges['CLASS_CONTAINS'].T.tolist()} == {
        ('base', 'base_go'), ('child', 'child_go')}


def test_superclasses_are_followed_all_the_way_up():
    classes = [('A', 1, 2), ('B', 3, 4), ('C', 5, 6)]
    chain = [('C', 'B'), ('B', 'A')]
    assert _relation(classes, chain, caller='C.f', of='A.f') == [0, 1, 0]
    assert _relation(classes, chain, caller='A.f', of='C.f') == [0, 0, 1]
    assert _relation(classes, [], caller='A.f', of='C.f') == [0, 0, 0]


def test_a_class_in_an_inheritance_cycle_is_not_its_own_superclass():
    assert _relation([('A', 1, 2), ('B', 3, 4)], [('A', 'B'), ('B', 'A')], caller='A.f', of='A.f') == [1, 0, 0]


def test_a_method_belongs_to_the_innermost_class():
    nested = [('Outer', 1, 9), ('Inner', 3, 5)]
    assert _relation(nested, [], caller='Inner.f', of='Outer.f') == [0, 0, 0]
    assert _relation(nested, [], caller='Inner.f', of='Inner.f') == [1, 0, 0]


# ── texts ─────────────────────────────────────────────────────────────────

def test_node_texts(graph, repo):
    t = features.node_texts(features.ProjectGraph(graph), repo)
    assert t['base_go'] == '# m.py Base.go\n@deco\ndef go(self, a):\n    return a'
    assert t['child'] == '# m.py Child\nclass Child(Base):\n    def go(self, a, b=1):\n        def inner():'
    assert t['file'].startswith('# m.py\nimport x\nLIMIT = 3\nclass Base:\n    def go(self, a):\nclass Child')
    assert t['external_x.go'] == 'x.go'


def test_a_definition_without_a_decorator_line_starts_at_its_own_line(graph, repo):
    expected = features.node_texts(features.ProjectGraph(graph), repo)
    for i in ('child', 'free_go'):
        del next(n for n in graph['nodes'] if n['id'] == i)['decorated_line_start']
    assert features.node_texts(features.ProjectGraph(graph), repo) == expected


def test_site_text_is_the_whole_call_then_its_surroundings(graph, repo):
    pg = features.ProjectGraph(graph)
    t = features.site_texts(pg, ['cs_1', 'cs_2'], repo)
    assert t['cs_1'].split('\n')[0] == 'self.go(é, "ş")'       # columns count bytes
    assert t['cs_2'].split('\n')[0] == 'x.go(1)'
    assert t['cs_1'].split('\n')[1:] == [                       # 3 lines before, 3 after
        'class Child(Base):', '    def go(self, a, b=1):', '        def inner():',
        '            self.go(é, "ş"); x.go(1)', '        return inner', 'def go():', '    pass']


# ── embeddings ────────────────────────────────────────────────────────────

def test_batches_cover_every_text_once_and_respect_the_budget():
    lengths = [5, 500, 40, 33, 7, 512]
    batches = embed.batches(lengths, budget=1024)
    assert sorted(i for b in batches for i in b) == list(range(6))
    assert all(len(b) == 1 or len(b) * embed.padded(max(lengths[i] for i in b)) <= 1024 for b in batches)


def test_equal_texts_share_one_row():
    texts, rows = embed.unique({'p': {'nodes': {'a': 'x', 'b': 'y'}, 'sites': {'s': 'x'}},
                                'q': {'nodes': {'a': 'y'}, 'sites': {}}})
    assert texts == ['x', 'y']
    assert rows == {'p': {'nodes': {'a': 0, 'b': 1}, 'sites': {'s': 0}}, 'q': {'nodes': {'a': 1}, 'sites': {}}}


def test_mean_pooling_ignores_the_padding():
    import torch
    hidden = torch.tensor([[[1., 2.], [3., 4.], [100., 100.]]])
    assert embed.mean_pool(hidden, torch.tensor([[1, 1, 0]])).tolist() == [[2., 3.]]


class _Words:
    """A tokenizer: one token per word, its id is its length; special tokens have ids 0-2."""
    cls_token, sep_token, sep_token_id = '<s>', '</s>', 2

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return [{'<s>': 0, '<encoder-only>': 1, '</s>': 2}.get(t, len(t)) for t in tokens]


def test_encoder_only_mode_and_the_limit_of_512_tokens():
    e = object.__new__(embed.Encoder)
    e.tokenizer = _Words()
    assert e.tokens('four words') == ([0, 1, 2, 4, 5, 2], False)
    assert e.tokens('abc ' * 508) == ([0, 1, 2, *[3] * 508, 2], False)
    assert e.tokens('abc ' * 509) == ([0, 1, 2, *[3] * 508, 2], True)


def test_every_vector_goes_to_its_own_text_whatever_the_batch():
    e = object.__new__(embed.Encoder)
    e.tokenizer, e.device = type('T', (), {'pad_token_id': 9}), 'cpu'

    class Model:
        config = type('C', (), {'hidden_size': 1})

        def __call__(self, ids, attention_mask):
            return type('O', (), {'last_hidden_state': ids.unsqueeze(-1).float()})
    e.model = Model()
    texts = [[1] * 40, [2], [3] * 500, [4, 6], [7] * 33]
    for budget in (64, 1024, 10 ** 6):
        assert e.encode(texts, budget).ravel().tolist() == [1, 2, 3, 5, 7]
