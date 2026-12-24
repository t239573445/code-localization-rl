"""Export numerical validation records and three case studies from saved validation runs."""
import argparse
import csv
import gzip
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from generate_report import RUNS, FIELDS, best_step, read_validation, mean_metrics, run_directory


def records(path):
    with path.open(encoding="utf8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def task_file(archive, split):
    return archive / "data/tasks" / f"{split}.jsonl"


def export(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    labels = {}
    for task in records(task_file(source, "validation")):
        key = task["problem_statement"].strip()
        if key in labels:
            raise ValueError("Ambiguous issue text")
        labels[key] = task
    train_repos = set()
    train_ids = set()
    for task in records(task_file(source, "train")):
        train_repos.add(task["repo"])
        train_ids.add(task["task_id"])
    cases = {}
    case_run = "gspo"
    case_dir = run_directory(source, case_run) / "validation"
    peak = best_step({int(p.stem): mean_metrics(read_validation(p))
                      for p in case_dir.glob("[0-9]*.jsonl")})
    with gzip.GzipFile(dest / "task_scores.csv.gz", "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, ["experiment", "step", "task_id", "repo", "repo_in_train", *FIELDS])
        writer.writeheader()
        for name in RUNS:
            paths = (run_directory(source, name) / "validation").glob("[0-9]*.jsonl")
            for path in sorted(paths, key=lambda p: int(p.stem)):
                seen = set()
                for row in records(path):
                    issue = row["input"].split("\nuser\nIssue:\n", 1)[1].rsplit("\nassistant\n", 1)[0].strip()
                    task = labels[issue]
                    ident = task["task_id"]
                    if ident in train_ids or ident in seen or int(path.stem) != row["step"]:
                        raise ValueError(f"Invalid task or step in {path.name}")
                    seen.add(ident)
                    writer.writerow(dict(experiment=name, step=row["step"], task_id=ident,
                                         repo=task["repo"], repo_in_train=int(task["repo"] in train_repos),
                                         **{f: row[f] for f in FIELDS}))
                    title = issue.splitlines()[0]
                    if name == case_run and row["step"] in (0, peak) and title in {
                        "Template parsing fails with AttributeError after removing core parser methods",
                        "Delta application fails when ignore_order=True for iterable items",
                        "Delta operations fail when applying iterable item removals",
                    }:
                        case = cases.setdefault(ident, {"experiment": case_run, "issue": title, "repo": task["repo"],
                            "gold_functions": sorted({v for change in task["file_changes"]
                                for v in (change["changes"]["edited_entities"] or [])}), "models": {}})
                        observations = re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", row["output"], re.S)
                        case["models"][str(row["step"])] = {
                            "score": row["reward"], "inspections": row["inspection_calls"],
                            "displayed_symbols": [[o.get("location") for line in obs.splitlines()
                                if line.startswith('{"path":') for o in [json.loads(line)]] for obs in observations],
                            "requested_actions": [json.loads(x) for x in re.findall(
                                r"<tool_call>\s*(.*?)\s*</tool_call>", row["output"], re.S)
                                if x.strip().startswith("{") and x.strip().endswith("}")],
                        }
                if seen != {task["task_id"] for task in labels.values()}:
                    raise ValueError(f"Incomplete evaluation at {path}")
    (dest / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    export(args.archive, args.out)
