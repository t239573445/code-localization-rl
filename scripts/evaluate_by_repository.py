"""Calculate task-weighted, repository-weighted and fixed-budget paired localization metrics."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/task_scores.csv.gz"


def load_pair(algorithm, step):
    pair = {0: {}, step: {}}
    with gzip.open(SCORES, "rt", encoding="utf8") as src:
        for row in csv.DictReader(src):
            step = int(row["step"])
            if row["experiment"] == algorithm and step in pair:
                key = row["task_id"]
                if key in pair[step]:
                    raise ValueError("Duplicate task")
                pair[step][key] = row
    a, b = pair.values()
    if len(a) != 100 or a.keys() != b.keys():
        raise ValueError("Mismatched validation cohorts")
    return a, b


def hit(row):
    return int(float(row["file_f1"]) > 0)


def analyze(algorithm="gspo"):
    report = json.loads((SCORES.parent / "summary.json").read_text(encoding="utf-8"))
    step = report["experiments"][algorithm]["best_validation_step"]
    base, selected_rows = load_pair(algorithm, step)
    groups = defaultdict(list)
    counts = defaultdict(int)
    held_out = set()
    for key in sorted(base):
        old, new = base[key], selected_rows[key]
        if old["repo"] != new["repo"]:
            raise ValueError("Mismatched repositories")
        groups[old["repo"]].append(key)
        if old["repo_in_train"] == "0":
            held_out.add(old["repo"])
        counts[hit(old), hit(new)] += 1
    repos = []
    for repo, keys in sorted(groups.items()):
        before = sum(hit(base[k]) for k in keys)
        after = sum(hit(selected_rows[k]) for k in keys)
        # Use a stable ID without consulting either model's prediction.
        selected = min(keys)
        changes = [hit(selected_rows[k]) - hit(base[k]) for k in keys]
        repos.append(dict(repo=repo, tasks=len(keys), base_hits=before, trained_hits=after,
                          delta=(after-before)/len(keys), selected_task=selected,
                          selected_base_hit=hit(base[selected]), selected_trained_hit=hit(selected_rows[selected]),
                          min_change=min(changes), max_change=max(changes)))
    rng = Random(42)
    deltas = [r["delta"] for r in repos]
    draws = sorted(mean(rng.choices(deltas, k=len(repos))) for _ in range(10000))
    same = [k for k in base if base[k]["inspection_calls"] == selected_rows[k]["inspection_calls"]]
    summary = dict(experiment=algorithm, step=step, tasks=len(base), repositories=len(repos), unseen_repositories=len(held_out),
        before_hits=sum(hit(r) for r in base.values()), after_hits=sum(hit(r) for r in selected_rows.values()),
        gained=counts[0,1], lost=counts[1,0], both_hit=counts[1,1], neither_hit=counts[0,0],
        macro_before=mean(r["base_hits"]/r["tasks"] for r in repos),
        macro_after=mean(r["trained_hits"]/r["tasks"] for r in repos),
        macro_paired_repo_bootstrap_95=[draws[249],draws[9749]],
        repositories_improved=sum(d>0 for d in deltas), repositories_declined=sum(d<0 for d in deltas),
        singleton_repos=sum(r["tasks"]==1 for r in repos),
        singleton_hits=[sum(r[key] for r in repos if r["tasks"]==1) for key in ("base_hits","trained_hits")],
        one_per_repo_hits=[sum(r[field] for r in repos)
                           for field in ("selected_base_hit", "selected_trained_hit")],
        one_per_repo_gain_range=[sum(r[field] for r in repos) for field in ("min_change", "max_change")],
        same_inspection_tasks=len(same), same_inspection_reward_increased=sum(
            float(selected_rows[k]["reward"])>float(base[k]["reward"]) for k in same))
    return summary, repos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    from generate_report import ALGORITHMS
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="gspo")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary, rows = analyze(args.algorithm)
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "repo_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (args.out / "by_repository.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
