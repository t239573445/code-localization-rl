import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.environment import LocalizationEnv, function_spans
from src.repository_workspace import WorkspaceManager


def test_function_search_keeps_late_matches_and_complete_locations(tmp_path, monkeypatch):
    monkeypatch.setattr('src.environment.ROOT', tmp_path)
    workspace = tmp_path/'data/workspaces/example'
    workspace.mkdir(parents=True)
    source = 'def earlier():\n' + ''.join(f'    value_{i} = "needle"\n' for i in range(20))
    source += '\ndef later():\n    return "needle"\n'
    (workspace/'module.py').write_text(source)
    row = {'workspace':'data/workspaces/example'}
    env = LocalizationEnv(SimpleNamespace(tasks={'example':row}))
    env.reset('example')
    first = env.search('needle')
    second = env.search('needle')
    assert first.split('\n[Inspection calls left:')[0] == second.split('\n[Inspection calls left:')[0]
    rows = [json.loads(line) for line in first.splitlines() if line.startswith('{')]
    assert {row['symbol'] for row in rows} == {'earlier', 'later'}
    assert len(rows) == 2
    assert all(row['location'] == row['path'] + ':' + row['symbol'] for row in rows)
    assert env._calls == 2
    assert 'return "needle"' in env.read_function('module.py', 'later')


def test_concurrent_search_shares_only_the_body(tmp_path, monkeypatch):
    repo = tmp_path / 'data/workspaces/example'
    repo.mkdir(parents=True)
    (repo / 'module.py').write_text('def example():\n    return "needle"\n')
    task = dict(task_id='one', workspace='data/workspaces/example', lazy_workspace=True)
    store = SimpleNamespace(tasks={'one': task}, workspace_manager=WorkspaceManager(tmp_path))
    envs = [LocalizationEnv(store) for _ in range(8)]
    for env in envs:
        env.reset('one')
    envs[0].list_files()
    run = Mock(wraps=LocalizationEnv._search_body)
    monkeypatch.setattr(LocalizationEnv, '_search_body', lambda self, *args: run(self, *args))
    barrier = Barrier(len(envs))

    def search(env):
        barrier.wait(timeout=5)
        return env.search('needle')

    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        results = list(pool.map(search, envs))
    assert run.call_count == 1
    assert 'Inspection calls left: 4' in results[0]
    assert all('Inspection calls left: 5' in result for result in results[1:])
    assert len({result.splitlines()[0] for result in results}) == 1
    for _ in range(4):
        envs[0].search('needle')
    with pytest.raises(ValueError, match='budget exhausted'):
        envs[0].search('needle')
    assert run.call_count == 1
    assert envs[0]._calls == 7 and envs[1]._calls == 1
    assert not envs[0]._tool_events[-1]['ok']


def test_failed_search_is_retried_and_patches_are_isolated(tmp_path):
    repo = tmp_path / 'data/workspaces/example'
    repo.mkdir(parents=True)
    (repo / 'a.py').write_text('a = 1\n')
    manager = WorkspaceManager(tmp_path)
    task = dict(task_id='one', workspace='data/workspaces/example')
    tree = manager.acquire(task)
    lookup = Mock(side_effect=[ValueError('failed'), 'ok'])
    key = ('a', '.', 2000)
    with pytest.raises(ValueError, match='failed'):
        tree.cached_search(key, lookup)
    assert tree.cached_search(key, lookup) == 'ok'
    assert tree.cached_search(('a', 'a.py', 2000), lambda: 'file') == 'file'
    assert tree.cached_search(('a', '.', 50), lambda: 'short') == 'short'
    patch = '--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n'
    other = manager.acquire(dict(task, patch=patch))
    assert other.cached_search(key, lambda: 'changed') == 'changed'


def test_nested_definitions_inside_control_flow():
    source = """class Parser:
    async def parse(self, value):
        try:
            match value:
                case 1:
                    def nested():
                        return lambda: 1
        except ValueError:
            class Error:
                pass
"""
    assert function_spans(source) == {
        'Parser': (1, 10), 'Parser.parse': (2, 10),
        'Parser.parse.nested': (6, 7), 'Parser.parse.Error': (9, 10),
    }
