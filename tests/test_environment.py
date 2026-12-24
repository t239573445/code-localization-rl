"""Exercise the same tools as the veRL loop without a model or training data."""
import inspect
import json

import pytest

from src.environment import LocalizationEnv, TaskStore, function_spans, build_prompt


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("src.environment.ROOT", tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "cart.py").write_text(
        "class Cart:\n"
        "    def shipping_fee(self, amount):\n"
        "        return 0 if amount > 100 else 8\n"
        "    def total(self, amount):\n"
        "        return amount + self.shipping_fee(amount)\n"
    )
    (repo / "notes.py").write_text("price = 10\n")
    row = {
        "repo": "shop", "split": "train", "workspace": "repo", "task_id": "order",
        "problem_statement": "Shipping charge at the threshold",
        "file_changes": [{"file": "cart.py", "changes": {
            "edited_modules": ["cart.py:Cart"], "edited_entities": ["cart.py:Cart.shipping_fee"],
        }}],
    }
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(row) + "\n")
    instance = LocalizationEnv(TaskStore([tasks]), trace_path=tmp_path / "trace.jsonl")
    instance.reset("order")
    return instance


def test_prompt_needs_only_the_issue_and_hides_labels(env):
    row = env._task
    messages = build_prompt({"problem_statement": row["problem_statement"]}, 6)
    assert messages == build_prompt({**row, "patch": "hidden"}, 6)
    assert messages[1] == {"role": "user", "content": "Issue:\n" + row["problem_statement"]}
    assert "6 inspection calls" in messages[0]["content"]
    assert "cart.py" not in json.dumps(messages)


def test_six_tools_only_and_no_score_in_submit_response(env):
    tools = {name for name, _ in inspect.getmembers(env, inspect.ismethod)
             if not name.startswith("_") and name not in {"reset", "get_reward"}}
    assert tools == {"list_files", "list_symbols", "read_function", "search", "read_lines", "submit"}
    assert "cart.py" in env.list_files()
    assert "Cart.shipping_fee" in env.list_symbols("cart.py")
    assert "Cart.shipping_fee" in env.search("shipping")
    assert "amount > 100" in env.read_function("cart.py", "Cart.shipping_fee")
    assert "Cart.shipping_fee" in env.read_lines("cart.py", 2, 3)
    result = env.submit([{"file": "cart.py", "class_name": "Cart", "function_name": "shipping_fee"}])
    assert result == "Localization recorded. End your response now."
    assert env.get_reward() == env.get_reward() == 3
    with pytest.raises(ValueError):
        env.list_files()
    record = json.loads(env._trace_path.read_text())
    assert record["submitted"] and record["calls"] == 5 and record["reward"] == 3


def test_budget_allows_separate_submission_and_resets(env):
    for _ in range(6):
        env.list_files()
    with pytest.raises(ValueError, match="budget exhausted"):
        env.list_files()
    env.submit([{"file": "cart.py"}])
    assert env.get_reward() == 1
    env.reset("order")
    assert env._calls == 0 and not env._closed and not env._tool_events
    assert env.get_reward() == 0


def test_rejects_paths_outside_current_task(env, tmp_path):
    hidden = tmp_path / "answer.py"
    hidden.write_text("not visible")
    (env._root / "link.py").symlink_to(hidden)
    for path in ("../answer.py", str(hidden), "link.py", ".git/config"):
        with pytest.raises(ValueError):
            env.read_lines(path)


def test_pagination_and_error_recovery(env):
    env._max_chars = 32
    first = env.list_symbols("cart.py")
    assert "Next offset: 1" in first
    assert "Cart.shipping_fee" in env.list_symbols("cart.py", offset=1)
    with pytest.raises(ValueError, match="Unknown function"):
        env.read_function("cart.py", "missing")
    assert not env._tool_events[-1]["ok"]
    assert "Cart.total" in env.read_function("cart.py", "total")
    assert function_spans("def broken(:") == {}

