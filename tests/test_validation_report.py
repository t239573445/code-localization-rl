"""Check the published comparison directly against all per-task scores."""
import csv
import gzip
import json
from collections import defaultdict

import pytest

from scripts.generate_report import (
    ALGORITHMS, FIELDS, RESULTS, ROOT, SCHEDULE, best_step, load_summary, mean_metrics, score_block,
)


def test_selection_excludes_base_and_uses_unrounded_reward():
    metrics = {0: {"reward": 2.0}, 100: {"reward": 1.20001}, 300: {"reward": 1.20002},
               200: {"reward": 1.20002}, 4340: {"reward": 1.0}}
    assert best_step(metrics) == 200
    with pytest.raises(ValueError):
        best_step({0: metrics[0]})


def test_published_results_use_one_evaluation_per_method():
    groups = defaultdict(dict)
    with gzip.open(RESULTS / "task_scores.csv.gz", "rt", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            group = groups[row["experiment"], int(row["step"])]
            assert row["task_id"] not in group
            group[row["task_id"]] = {field: float(row[field]) for field in FIELDS}

    summary = load_summary(RESULTS / "summary.json")
    assert set(summary) == set(ALGORITHMS)
    assert set(groups) == {(name, step) for name in ALGORITHMS for step in SCHEDULE}
    cohort = set(next(iter(groups.values())))
    assert len(cohort) == 100
    with (RESULTS / "best_validation.csv").open(encoding="utf-8-sig") as src:
        best = list(csv.DictReader(src))
    assert len(best) == len(ALGORITHMS)
    assert {r["experiment"] for r in best} == set(ALGORITHMS)
    for row in best:
        name = row["experiment"]
        metrics = {}
        for step in SCHEDULE:
            tasks = groups[name, step]
            assert tasks.keys() == cohort
            metrics[step] = mean_metrics(tasks)
            assert metrics[step] == pytest.approx(summary[name]["metrics"][step])
        chosen = max(SCHEDULE[1:], key=lambda step: metrics[step]["reward"])
        assert chosen == int(row["step"]) == summary[name]["best_validation_step"]
        for key, value in metrics[chosen].items():
            assert float(row[key]) == pytest.approx(value)
    for path in (ROOT / "README.md", RESULTS / "comparison.md"):
        assert score_block(summary) in path.read_text(encoding="utf-8")
    cases = json.loads((RESULTS / "cases.json").read_text(encoding="utf-8"))
    assert len(cases) == 3
    for case in cases.values():
        peak = summary[case["experiment"]]["best_validation_step"]
        assert set(case["models"]) == {"0", str(peak)}


def test_training_baseline_is_one_recorded_evaluation():
    report = json.loads((RESULTS / "summary.json").read_text())
    summary = load_summary(RESULTS / "summary.json")
    source = report["baseline"]
    assert source == {"experiment": "gspo_standard", "step": 0}
    before = summary[source["experiment"]]["metrics"][source["step"]]
    lines = score_block(summary).splitlines()
    assert lines[2].split("|")[1:-1] == [
        " 训练前 ", " 0 ", f" {before['reward']:.4f} ", f" {before['file_f1']:.2%} ",
        f" {before['module_f1']:.2%} ", f" {before['function_f1']:.2%} ",
        f" {before['all_three_exact']} 题 ", f" {before['submitted']:.0%} ",
        f" {before['inspection_calls']:.2f} ",
    ]
    assert len(lines) == len(ALGORITHMS) + 3
    for name, run in summary.items():
        best = run["metrics"][run["best_validation_step"]]["reward"]
        pair = report["paired_comparisons"][name + "_best_minus_baseline"]
        assert pair["mean_delta"] == pytest.approx(best - before["reward"])
    assert "训练前" not in score_block({"dapo": summary["dapo"]})
