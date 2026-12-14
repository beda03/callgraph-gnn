"""pipeline/dataset.py (project splits, roles) and batch.py's pytest parsing."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import batch  # noqa: E402  # pyright: ignore[reportMissingImports]
import dataset  # noqa: E402  # pyright: ignore[reportMissingImports]
from align import is_test_path  # noqa: E402  # pyright: ignore[reportMissingImports]


def _row(i, status, test, label_kind='project', inst=False):
    return {
        'site_id': f's{i}', 'path': 'tests/t.py' if test else 'pkg/m.py',
        'line': i, 'col': 0, 'end_line': i, 'end_col': 5, 'caller': 'c', 'text': 'f()',
        'callee_name': 'f', 'callee_obj': None, 'callee_kind': 'name', 'callee_binding': None,
        'is_test_code': test, 'ltb_status': status,
        'ltb_target': 'T' if status == 'resolved' else None,
        'ltb_correct': True if status == 'resolved' else None,
        'runtime_callees': ['T'] if label_kind == 'project' else [],
        'runtime_callee_qualnames': ['f'], 'instantiated_classes': ['K'] if inst else [],
        'observations': 3, 'label_kind': label_kind,
    }


@pytest.fixture
def data(tmp_path):
    runs = []
    for k in range(10):
        name = f'p{k}'
        d = tmp_path / name
        d.mkdir()
        rows = ([_row(i, 'external', False, inst=(i == 0)) for i in range(k + 1)]
                + [_row(100 + i, 'dynamic', True) for i in range(2)]
                + [_row(200, 'resolved', False), _row(201, 'resolved', True),
                   _row(300, 'external', False, label_kind='library')])
        (d / 'labels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        runs.append({'project': name, 'status': 'ok'})
    runs.append({'project': 'gone', 'status': 'dropped'})
    (tmp_path / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs))
    return tmp_path


def test_splits_are_by_project_and_deterministic(data):
    ex, meta = dataset.build(data, seed=1)
    s = meta['splits']
    assert len(s['val']) == len(s['test']) == 2 and len(s['train']) == 6   # round(10 * .15)
    assert not (set(s['train']) & set(s['val'])) and not (set(s['val']) & set(s['test']))
    assert 'gone' not in meta['projects']
    assert dataset.build(data, seed=1)[1]['splits'] == s
    for e in ex:
        assert e['split'] == meta['projects'][e['project']]['split']


def test_roles_held_out_projects_only_give_src_unresolved_eval_rows(data):
    ex, meta = dataset.build(data, seed=1)
    held = [e for e in ex if e['split'] != 'train']
    assert held and all(e['role'] == 'eval' and not e['is_test_code']
                        and e['ltb_status'] != 'resolved' for e in held)
    train = [e for e in ex if e['split'] == 'train']
    assert {e['role'] for e in train} == {'main', 'test_code', 'resolved_edge'}
    for e in train:
        assert e['is_test_code'] == (e['role'] == 'test_code') or e['role'] == 'resolved_edge'
        assert (e['mask_call_site'] == e['site_id']) == (e['role'] == 'resolved_edge')
    assert all(e['labels'] for e in ex)                     # library-only sites never appear
    sm = dataset.summary(ex)
    n_main = sum(e['role'] == 'main' for e in train)
    assert sm['train_size']['A'] == n_main
    assert sm['train_size']['D'] == len(train)
    assert sm['test']['eval_excl_instantiation'] == sm['test']['eval'] - 2   # one per project


def test_dev_project_is_refused(data):
    (data / 'ltb').mkdir()
    with open(data / 'runs.jsonl', 'a') as f:
        f.write(json.dumps({'project': 'ltb', 'status': 'ok'}) + '\n')
    with pytest.raises(SystemExit, match='development set'):
        dataset.build(data, seed=1)


def test_is_test_path_case_and_declared_roots():
    assert is_test_path('Tests/test_image.py') and is_test_path('Tests/helper.py')
    assert is_test_path('t/unit/app/helpers.py', ('t',))
    assert not is_test_path('t/unit/app/helpers.py')
    assert not is_test_path('tool/x.py', ('t',))
    assert not is_test_path('src/pkg/testing_utils.py')


def test_batch_parses_pytest_output():
    out = 'tests/a.py::t1\ntests/a.py::t2\n\n2 tests collected, 3 errors in 0.20s\n'
    assert batch.collected(out) == (2, 3)
    assert batch.collected('no tests collected in 0.01s\n') == (0, 0)
    assert batch.pytest_summary('..F\n1 failed, 754 passed, 19 skipped, 1 warning in 9.1s\n') == {
        'failed': 1, 'passed': 754, 'skipped': 19, 'warning': 1}
    assert batch.pytest_summary('==== 5 errors in 1.0s ====') == {'error': 5}


def test_batch_loosens_requirements_recursively(tmp_path):
    (tmp_path / 'base.txt').write_text('numpy==1.24.1  # pinned\nrequests[socks]>=2 ; python_version>"3"\n')
    (tmp_path / 'dev.txt').write_text('-r base.txt\n-e .\ngit+https://x/y.git\n# c\npytest~=7.0\n')
    assert batch.loosen(tmp_path / 'dev.txt') == [
        'numpy', 'requests[socks]; python_version>"3"', 'pytest']


@pytest.fixture
def data15(tmp_path):
    runs = []
    for k in range(15):
        d = tmp_path / f'p{k:02d}'
        d.mkdir()
        rows = ([_row(i, 'external', False, inst=(i == 0)) for i in range(k + 1)]
                + [_row(100, 'dynamic', True), _row(200, 'resolved', False)])
        (d / 'labels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        runs.append({'project': d.name, 'status': 'ok'})
    (tmp_path / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs))
    return tmp_path


def test_cv_every_project_is_tested_exactly_once(data15):
    ex, meta = dataset.build_cv(data15, k=5, seed=3)
    assert sorted(len(v) for v in meta['folds'].values()) == [3] * 5
    tested = []
    for f in range(5):
        sel = dataset.select(ex, meta, f, 'B')
        proj = {s: {e['project'] for e in v} for s, v in sel.items()}
        assert not (proj['train'] & proj['val']) and not (proj['val'] & proj['test'])
        assert not (proj['train'] & proj['test'])
        assert all(e['role'] == 'eval' and not e['is_test_code'] and e['ltb_status'] != 'resolved'
                   for e in sel['val'] + sel['test'])
        assert {e['role'] for e in sel['train']} == {'main', 'test_code'}
        assert {e['role'] for e in dataset.select(ex, meta, f, 'A')['train']} == {'main'}
        assert len(dataset.select(ex, meta, f, 'D')['train']) > len(sel['train'])
        tested += sorted(proj['test'])
    assert sorted(tested) == sorted(meta['projects'])            # each once
    assert dataset.build_cv(data15, k=5, seed=3)[1]['folds'] == meta['folds']
    # each site appears once in the CV file
    assert len({(e['project'], e['site_id']) for e in ex}) == len(ex)


def test_cv_folds_are_size_stratified(data15):
    _, meta = dataset.build_cv(data15, k=5, seed=3)
    sizes = {n: p.get('main', 0) for n, p in meta['projects'].items()}
    totals = [sum(sizes[n] for n in v) for v in meta['folds'].values()]
    assert max(totals) - min(totals) <= 15          # one per block: big ones spread out
    biggest = sorted(sizes, key=lambda n: sizes[n], reverse=True)[:5]
    assert len({meta['projects'][n]['fold'] for n in biggest}) == 5


def test_cv_summary():
    s = dataset.cv_summary({0: [True, False], 1: [True, True, True, False]})
    assert s['micro'] == 4 / 6 and s['fold_mean'] == (0.5 + 0.75) / 2 and s['n'] == 6
