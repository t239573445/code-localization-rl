#!/usr/bin/env python3
"""Build tables and figures from validation rows."""

import argparse
import csv
import math
import hashlib
import json
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNS = {
    "grpo": ("GRPO", "algorithm_comparison/grpo", "#7E2F8E"),
    "dapo": ("DAPO", "algorithm_comparison/dapo", "#77AC30"),
    "gspo_standard": ("标准 GSPO", "algorithm_comparison/gspo_standard", "#0072BD"),
    "gspo": ("GSPO（仅中心化）", "algorithm_comparison/gspo", "#D95319"),
    "ngrpo": ("NGRPO", "algorithm_comparison/ngrpo", "#EDB120"),
}
ALGORITHMS = tuple(RUNS)
BASELINE_RUN = "gspo_standard"
SCHEDULE = (*range(0, 4340, 100), 4340)
FIELDS = ("reward", "file_f1", "module_f1", "function_f1", "submitted", "inspection_calls")


def run_directory(archive, name):
    return archive / "runs" / RUNS[name][1]


def read_validation(path):
    step = int(path.stem)
    data = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["step"] != step:
                raise ValueError(f"Unexpected step in {path}")
            task = json.dumps([row["input"], row["gts"]], sort_keys=True, ensure_ascii=False)
            key = hashlib.sha256(task.encode()).hexdigest()
            if key in data:
                raise ValueError(f"Duplicate task in {path}")
            if abs(row["reward"] - sum(row[field] for field in FIELDS[1:4])) > 1e-5:
                raise ValueError(f"Reward and F1 values disagree in {path}")
            if not all(math.isfinite(row[field]) for field in FIELDS):
                raise ValueError(f"Invalid number in {path}")
            data[key] = {f: row[f] for f in FIELDS}
    if len(data) != 100:
        raise ValueError(f"Expected 100 tasks in {path}, found {len(data)}")
    return data


def mean_metrics(data):
    rows = list(data.values())
    return {
        "tasks": len(rows),
        **{key: statistics.mean(row[key] for row in rows) for key in FIELDS},
        "file_hits": sum(row["file_f1"] > 0 for row in rows),
        "file_exact": sum(row["file_f1"] == 1 for row in rows),
        "function_hits": sum(row["function_f1"] > 0 for row in rows),
        "all_three_exact": sum(all(row[key] == 1 for key in FIELDS[1:4]) for row in rows),
    }


def best_step(metrics):
    """Choose one complete post-training evaluation by unrounded mean reward."""
    candidates = [step for step in metrics if step > 0]
    if not candidates:
        raise ValueError("No post-training validation")
    return max(candidates, key=lambda step: (metrics[step]["reward"], -step))


def ranked(summaries):
    points = []
    for name, run in summaries.items():
        step = best_step(run["metrics"])
        points.append((name, step, run["metrics"][step]))
    return sorted(points, key=lambda p: -p[2]["reward"])


def paired_reward(before, after):
    delta = [after[key]["reward"] - before[key]["reward"] for key in sorted(before)]
    rng = random.Random(20261204)
    bootstrap = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    improved = sum(d > 1e-7 for d in delta)
    declined = sum(d < -1e-7 for d in delta)
    return {
        "mean_delta": statistics.mean(delta), "improved": improved, "declined": declined,
        "tied": len(delta) - improved - declined,
        "task_bootstrap_95_percent": [bootstrap[250], bootstrap[9749]],
    }


def collect(archive=ROOT):
    summaries, records = {}, {}
    reference = None
    for name, (label, _, _) in RUNS.items():
        run = run_directory(archive, name)
        checkpoints = {
            int(path.stem): read_validation(path)
            for path in sorted((run / "validation").glob("[0-9]*.jsonl"), key=lambda p: int(p.stem))
        }
        if tuple(checkpoints) != SCHEDULE:
            raise ValueError(f"Incomplete evaluation schedule in {run}. Use summarize_validation.py for partial runs.")
        for data in checkpoints.values():
            if reference is None:
                reference = data.keys()
            if reference != data.keys():
                raise ValueError(f"Validation task set changed in {name}")
        metrics = {step: mean_metrics(data) for step, data in checkpoints.items()}
        records[name] = checkpoints
        step = int((run / "latest_checkpointed_iteration.txt").read_text())
        if max(metrics) > step:
            raise ValueError(f"Validation exceeds saved step in {name}")
        peak = best_step(metrics)
        summaries[name] = {
            "label": label, "checkpoint_step": step, "latest_validation_step": max(metrics),
            "best_validation_step": peak, "best_checkpoint_packaged": peak == step,
            "metrics": metrics,
        }
    comparisons = {}
    baseline = records[BASELINE_RUN][0]
    reference_step = summaries["gspo"]["best_validation_step"]
    for name, rows in records.items():
        peak = summaries[name]["best_validation_step"]
        comparisons[f"{name}_best_minus_baseline"] = paired_reward(baseline, rows[peak])
        if name != BASELINE_RUN:
            comparisons[f"{name}_best_minus_own_step_zero"] = paired_reward(rows[0], rows[peak])
        if name != "gspo":
            comparisons[f"{name}_best_minus_gspo_best"] = paired_reward(
                records["gspo"][reference_step], rows[peak])
    return summaries, comparisons


def save_tables(summaries, comparisons, dest=RESULTS):
    dest.mkdir(parents=True, exist_ok=True)
    selection = {"metric": "reward", "aggregation": "mean", "exclude_step_zero": True,
                 "tie_break": "earliest", "split": "validation"}
    (dest / "summary.json").write_text(
        json.dumps({"selection": selection, "baseline": {"experiment": BASELINE_RUN, "step": 0},
                    "experiments": summaries, "paired_comparisons": comparisons},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = list(next(iter(summaries["gspo"]["metrics"].values())))
    history = [(name, step, stats) for name, run in summaries.items()
               for step, stats in run["metrics"].items()]
    for filename, points in (("validation_metrics.csv", history), ("best_validation.csv", ranked(summaries))):
        with (dest / filename).open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["experiment", "step", *fields])
            writer.writeheader()
            for name, step, stats in points:
                writer.writerow({"experiment": name, "step": step, **stats})


def score_block(summaries):
    rows = [
        "| 算法 | 步数 | 平均奖励 | 文件 F1 | 模块 F1 | 函数 F1 | 三级全对 | 提交率 | 平均查询次数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    points = ranked(summaries)
    if BASELINE_RUN in summaries and 0 in summaries[BASELINE_RUN]["metrics"]:
        points.insert(0, (BASELINE_RUN, 0, summaries[BASELINE_RUN]["metrics"][0]))
    for name, step, m in points:
        method = "训练前" if step == 0 else RUNS[name][0]
        rows.append(f"| {method} | {step:,} | {m['reward']:.4f} | {m['file_f1']:.2%} | "
                    f"{m['module_f1']:.2%} | {m['function_f1']:.2%} | {m['all_three_exact']} 题 | "
                    f"{m['submitted']:.0%} | {m['inspection_calls']:.2f} |")
    return "\n".join(rows)


def write_comparison(summaries, dest):
    names = ALGORITHMS
    lines = ["# 缺陷定位验证结果", "",
             "每组在相同的 100 道题上评测 45 次。第 0 步仅用于记录底座表现。"
             "在其余 44 次中，按未舍入的平均奖励选取最高的一次，并列时取较早的一步。"
             "每行所有指标均来自该次评测。", "", score_block(summaries), "",
             "选取步数和报告分数使用同一验证集，结果只描述这批题上的表现。"
             "随附的 LoRA 权重均为第 4,340 步，分步记录可用于核对对应分数。", "",
             "[最佳评测明细](best_validation.csv) · [各次验证明细](validation_metrics.csv) · "
             "[逐题得分](task_scores.csv.gz)", "", "## 训练后各次验证的平均奖励", "",
             "加粗数字标出每组入选的评测。", "",
             "| 步数 | " + " | ".join(RUNS[name][0] for name in names) + " |",
             "|---:" * (len(names) + 1) + "|"]
    for step in SCHEDULE[1:]:
        cells = []
        for name in names:
            run = summaries[name]
            value = f"{run['metrics'][step]['reward']:.4f}"
            cells.append(f"**{value}**" if step == run["best_validation_step"] else value)
        lines.append(f"| {step:,} | " + " | ".join(cells) + " |")
    (dest / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plots(summaries, dest=RESULTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    dest.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(dest / f"{name}.png")
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)

    base = summaries[BASELINE_RUN]["metrics"][0]
    with plt.style.context(Path(__file__).with_name("plot_style.mplstyle")):
        # MATLAB lines palette, boxed axes and inward ticks.
        fig, ax = plt.subplots(figsize=(9, 4.9))
        fig.subplots_adjust(left=.092, bottom=.138, right=.975, top=.964)
        for side in ax.spines.values():
            side.set(visible=True, color="#262626", linewidth=.8)
        ax.set(xlim=(0, 4500), ylim=(.45, 1.4), xlabel="训练步数", ylabel="平均奖励")
        ax.set_xticks(range(0, 4501, 500))
        ax.set_yticks([i / 10 for i in range(5, 15)])
        ax.tick_params(axis="both", direction="in", top=True, right=True,
                       length=4.5, width=.75, colors="#262626", pad=5, labelsize=10)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(["Liberation Sans", "DejaVu Sans"])
        ax.grid(True, color="#262626", alpha=.15, linewidth=.6)
        # The curves contain only the 44 post-training observations for each run.
        for name in ("gspo_standard", "gspo", "grpo", "dapo", "ngrpo"):
            label, _, color = RUNS[name]
            values = summaries[name]["metrics"]
            steps = sorted(step for step in values if step > 0)
            ax.plot(steps, [values[step]["reward"] for step in steps],
                    color=color, linewidth=1.35, label=label)
        ax.axhline(base["reward"], linestyle="--", color="#555555", linewidth=1, label="训练前")
        legend = ax.legend(loc="lower right", bbox_to_anchor=(.986, .116), ncols=2,
                           handlelength=2.6, handletextpad=.65, columnspacing=1.6,
                           borderpad=.6, fontsize=9.5, frameon=True, fancybox=False,
                           facecolor="white", framealpha=1, edgecolor="#262626")
        legend.get_frame().set_linewidth(.7)
        save(fig, "reward_curves")

        fig, ax = plt.subplots(figsize=(7, 3.32))
        fig.subplots_adjust(left=.18, right=.97, bottom=.16, top=.83)
        fields = ["file_f1", "module_f1", "function_f1", "all_three_exact"]

        def percentages(m):
            return [100 * (m[k] / m["tasks"] if k == "all_three_exact" else m[k]) for k in fields]

        run = summaries[BASELINE_RUN]
        best = run["best_validation_step"]
        before = percentages(base)
        after = percentages(run["metrics"][best])
        limit = max(80, math.ceil((max(before + after) + 6) / 10) * 10)
        color = RUNS[BASELINE_RUN][2]
        ax.set_title(f"{RUNS[BASELINE_RUN][0]} 训练前后的定位效果", loc="left")
        ax.set_yticks(range(4), ["文件 F1", "模块 F1", "函数 F1", "三级全对率"], fontsize=10.5)
        ax.set(xlim=(-.5, limit), ylim=(3.56, -.56))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
        ax.grid(axis="x")
        for y, (left, right) in enumerate(zip(before, after)):
            ax.hlines(y, left, right, linewidth=1.7, color="#aebbc6")
            ax.scatter(left, y, s=32, facecolor="white", edgecolor="#606c75", zorder=3)
            ax.scatter(right, y, s=33, color=color, zorder=3)
            for val, dy, ink in [(left, -13, "#4d5b67"), (right, 13, color)]:
                ax.annotate(f"{val:.1f}", (val, y), xytext=(0, dy), textcoords="offset points",
                            ha="center", va="center", color=ink, fontsize=9.6)
        ax.legend(handles=[
            Line2D([], [], marker="o", ls="none", ms=6, mfc="white", mec="#606c75", label="训练前"),
            Line2D([], [], marker="o", ls="none", ms=6, color=color, label=f"第 {best:,} 步"),
        ], loc="lower right", handlelength=1, borderaxespad=.3)
        save(fig, "localization_before_after")

        points = ranked(summaries)
        labels = [f"{RUNS[name][0]}   ·   {step:,} 步" for name, step, _ in points]
        fig, ax = plt.subplots(figsize=(9.2, 4.05))
        fig.subplots_adjust(left=.275, right=.96, top=.80, bottom=.14)
        totals = [0.0] * len(points)
        for key, label, color in zip(fields[:3], ["文件 F1", "模块 F1", "函数 F1"],
                                     ["#cddfea", "#7ea8c7", "#245381"]):
            values = [m[key] for _, _, m in points]
            ax.barh(labels, values, left=totals, height=.58, color=color, label=label,
                    edgecolor="white", linewidth=.75)
            totals = [a + b for a, b in zip(totals, values)]
        for y, (_, _, m) in enumerate(points):
            ax.annotate(f"{m['reward']:.4f}", (totals[y], y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=10)
        ax.set_xlim(0, max(totals) * 1.15)
        ax.invert_yaxis()
        ax.tick_params(axis="y", pad=8, labelsize=10.5)
        ax.grid(axis="x")
        ax.set_title("各组最高平均奖励", loc="left", pad=16)
        ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1.035),
                  borderaxespad=0, handlelength=1.2, handletextpad=.5, columnspacing=1.5)
        save(fig, "algorithm_comparison_best")


def load_summary(path):
    summaries = json.loads(path.read_text(encoding="utf-8"))["experiments"]
    for run in summaries.values():
        run["metrics"] = {int(k): v for k, v in run["metrics"].items()}
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--plots-only", action="store_true", help="Redraw figures from the output directory's summary.json")
    args = parser.parse_args()
    if args.plots_only:
        plots(load_summary(args.out / "summary.json"), args.out)
        raise SystemExit(0)
    collected, paired = collect(args.archive)
    save_tables(collected, paired, args.out)
    write_comparison(collected, args.out)
    plots(collected, args.out)
