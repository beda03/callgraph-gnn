"""The data package (pipeline/package.py), pinned commits, and running without LTB."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import batch  # noqa: E402  # pyright: ignore[reportMissingImports]
import ltb  # noqa: E402  # pyright: ignore[reportMissingImports]
import package  # noqa: E402  # pyright: ignore[reportMissingImports]


def test_source_text_that_no_experiment_reads_is_left_out():
    graph = {'nodes': [{'id': 'a', 'docstring': 'long text', 'decorators': ['@x("""code""")'], 'qualname': 'A.f',
                        'parameters': [{'name': 'p', 'default': 'secret()', 'kind': 'positional'}]},
                       {'id': 'external_b'}],
             'call_sites': [{'id': 'cs_1', 'callee_obj': 'x' * 5000, 'text': 'x.f()'},
                            {'id': 'cs_2', 'callee_obj': None, 'text': 'f()'}], 'edges': []}
    out = package.slim_graph(graph)
    assert out['nodes'][0] == {'id': 'a', 'qualname': 'A.f', 'parameters': [{'name': 'p', 'kind': 'positional'}]}
    assert out['nodes'][1] == {'id': 'external_b'}
    assert [s['callee_obj'] for s in out['call_sites']] == ['x' * package.MAX_TEXT, None]


def test_local_addresses_are_removed_at_any_depth():
    record = {'ltb': {'version': '0.2.0', 'commit': 'c8', 'url': 'file:///Users/someone/LTB'}, 'x': [{'url': 'file:///a'}],
              'trace_headers': [{'root': '/Users/someone/repos/b', 'python': '3.12'}],
              'repo': 'https://github.com/a/b'}
    assert package.without_local_addresses(record, '/Users/someone') == {
        'ltb': {'version': '0.2.0', 'commit': 'c8'}, 'x': [{}], 'trace_headers': [{'python': '3.12'}], 'repo': 'https://github.com/a/b'}


def test_a_personal_path_stops_the_package(tmp_path):
    (tmp_path / 'ok.json').write_text('{}')
    package.check_no_personal_paths(tmp_path, '/Users/someone')
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'bad.jsonl').write_text('{"p": "/Users/someone/x"}')
    with pytest.raises(RuntimeError, match='bad.jsonl'):
        package.check_no_personal_paths(tmp_path, '/Users/someone')


def test_clone_checks_out_the_recorded_commit_and_not_the_date(tmp_path, monkeypatch):
    (tmp_path / '.git').mkdir()
    calls = []

    def run(cmd, log, dl, **kw):
        calls.append(cmd)
        return 0, 'by-date\n' if 'rev-list' in cmd else 'origin/main\n'
    monkeypatch.setattr(batch, 'run', run)
    assert batch.clone({'repo': 'a/b', 'commit': 'abc'}, tmp_path, '2023-01-18', None, None) == 'abc'
    assert any('checkout' in c and c[-1] == 'abc' for c in calls)
    assert batch.clone({'repo': 'a/b'}, tmp_path, '2023-01-18', None, None) == 'by-date'


def test_every_project_of_the_dataset_has_its_commit():
    projects = json.loads((ROOT / 'pipeline' / 'projects.json').read_text())['projects']
    commits = [p['commit'] for p in projects if 'commit' in p]
    assert len(commits) == 45 and all(len(c) == 40 for c in commits)       # 46 permissive; akshare has none


def test_ltb_is_no_dependency_and_its_absence_is_explained(monkeypatch, tmp_path):
    assert 'LTB"' not in (ROOT / 'pyproject.toml').read_text() and '"ltb"' not in (ROOT / 'pyproject.toml').read_text()
    monkeypatch.delenv('LTB_BIN', raising=False)
    monkeypatch.setattr(ltb.sys, 'executable', str(tmp_path / 'python'))
    monkeypatch.setattr(ltb.shutil, 'which', lambda _: None)
    with pytest.raises(RuntimeError, match='not public'):
        ltb.executable()
