from __future__ import annotations

import hashlib
from types import SimpleNamespace

from src.environment import LocalizationEnv, multilevel_scores
from src.repository_workspace import WorkspaceManager


def test_multilevel_reward_handles_class_method_and_file_only_labels():
    changes = [
        {"file": "pkg/parser.py", "changes": {"edited_modules": ["pkg/parser.py:Parser"],
         "edited_entities": ["pkg/parser.py:Parser.parse"]}},
        {"file": "pkg/constants.py", "changes": {"edited_modules": None, "edited_entities": None}},
    ]
    exact = multilevel_scores([
        {"file": "pkg/parser.py", "class_name": "Parser", "function_name": "parse"},
        {"file": "pkg/constants.py"},
    ], changes)
    assert exact == {"file_f1": 1.0, "module_f1": 1.0, "function_f1": 1.0}
    wrong = multilevel_scores([{"file": "pkg/constants.py"}], changes)
    assert wrong == {"file_f1": 2 / 3, "module_f1": 0.0, "function_f1": 0.0}


def test_private_task_workspaces_do_not_mutate_shared_source(tmp_path):
    workspace = tmp_path / "data/workspaces/repo"
    workspace.mkdir(parents=True)
    source = workspace / "module.py"
    source.write_text("value = 1\n")
    patch1 = """diff --git a/module.py b/module.py
--- a/module.py
+++ b/module.py
@@ -1 +1 @@
-value = 1
+value = 2
"""
    patch2 = patch1.replace("value = 2", "value = 3")
    manager = WorkspaceManager(tmp_path)
    one = manager.acquire({"task_id": "one", "workspace": "data/workspaces/repo", "patch": patch1,
                           "patch_sha256": hashlib.sha256(patch1.encode()).hexdigest()})
    two = manager.acquire({"task_id": "two", "workspace": "data/workspaces/repo", "patch": patch2,
                           "patch_sha256": hashlib.sha256(patch2.encode()).hexdigest()})
    assert (one.path / "module.py").read_text() == "value = 2\n"
    assert (two.path / "module.py").read_text() == "value = 3\n"
    assert source.read_text() == "value = 1\n"
    assert one.path != two.path


def test_localization_env_awards_file_only_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr('src.environment.ROOT', tmp_path)
    workspace = tmp_path / "data/workspaces/repo"
    workspace.mkdir(parents=True)
    (workspace / "constants.py").write_text("ANSWER = 42\n")
    row = {"task_id": "file-only", "workspace": "data/workspaces/repo", "repo": "repo",
           "file_changes": [{"file": "constants.py", "changes": {"edited_modules": None, "edited_entities": None}}],
           "split": "train"}
    env = LocalizationEnv(SimpleNamespace(tasks={"file-only": row}))
    env.reset("file-only")
    assert env.submit([{"file": "constants.py"}]) == "Localization recorded. End your response now."
    assert env.get_reward() == 1.0
