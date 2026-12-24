#!/usr/bin/env python
"""Read existing runs without starting training. List every available validation."""
import argparse
import json
from pathlib import Path

from generate_report import ROOT, RUNS, best_step, score_block, read_validation, mean_metrics, run_directory


def summarize(archive):
    table = {}
    cohort = None
    for name, (label, _, _) in RUNS.items():
        run = run_directory(archive, name)
        metrics = {}
        for path in sorted((run / "validation").glob("[0-9]*.jsonl"), key=lambda p: int(p.stem)):
            data = read_validation(path)
            if cohort is None:
                cohort = set(data)
            if data.keys() != cohort:
                raise ValueError(f"Different validation tasks in {path}")
            metrics[int(path.stem)] = mean_metrics(data)
        if metrics:
            peak = best_step(metrics) if any(metrics) else None
            table[name] = {"label": label, "metrics": metrics, "best_validation_step": peak}
    return table


def render(table):
    rows = list(table.values())
    steps = sorted({k for row in rows for k in row["metrics"]})
    available = {name: run for name, run in table.items() if run["best_validation_step"] is not None}
    lines = ["# 缺陷定位百题验证平均奖励", ""]
    if available:
        lines += ["## 各组已评测步数中的最佳结果", "", score_block(available), ""]
    lines += ["## 分步记录", "", "第 0 步是底座。空位表示缺少验证记录。", "",
             "| 步数 | " + " | ".join(row["label"] for row in rows) + " |", "|---:|" + "---:|" * len(rows)]
    for step in steps:
        cells = [f"{r['metrics'][step]['reward']:.4f}" if step in r["metrics"] else "—" for r in rows]
        lines.append(f"| {step} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT, help="Directory containing runs/")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    table = summarize(args.archive)
    if not table:
        parser.error("No validation files in the selected archive.")
    if args.report:
        args.report.write_text(render(table), encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False, indent=2))

