"""Materialize the SWE-smith localization tasks.

Each synthetic SWE-Smith repository is downloaded once from the public
``swesmith`` organization. Task patches are validated against that shared
snapshot and stored in JSONL; each live task gets a private hardlinked copy
with changed files detached, so simultaneous tasks cannot corrupt each other.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.repository_workspace import apply_patch, patch_paths

DATA = ROOT / "data/raw"
WORKSPACES = ROOT / "data/workspaces/repositories"
TASKS = ROOT / "data/tasks"

# These task patches depend on a specific revision of their source repository.
PATCH_REFS = {
    "swesmith/pandas-dev__pandas.95280573": "53b043ab929fc0d04be16a1a24c05201270f1494",
    "swesmith/scanny__python-pptx.278b47b1": "55cbb3d03e2776f565b3ff26032c75b3f4872ffc",
}


def fetch_source(repo: str, staging: Path) -> None:
    ref = PATCH_REFS.get(repo, "main")
    if repo == "swesmith/pandas-dev__pandas.95280573":
        # This repository's export-ignore rules hide Python files used by the tasks.
        subprocess.run(["git", "init", "-q", str(staging)], check=True)
        subprocess.run(["git", "-C", str(staging), "fetch", "--depth=1",
                        f"https://github.com/{repo}.git", ref], check=True, timeout=600)
        subprocess.run(["git", "-C", str(staging), "checkout", "--detach", "FETCH_HEAD"],
                       check=True, timeout=120)
        shutil.rmtree(staging / ".git")
        return

    url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                parts = Path(member.name).parts[1:]
                if not parts or not member.isfile() or any(p in {"..", ".git"} for p in parts):
                    continue
                target = staging.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def download_repo(repo: str) -> Path:
    if not re.fullmatch(r"swesmith/[A-Za-z0-9_][A-Za-z0-9_.-]*", repo):
        raise ValueError(f"Unexpected repository: {repo}")
    target = WORKSPACES / repo.replace("/", "__")
    if target.is_dir() and not target.is_symlink() and any(target.iterdir()):
        return target
    for attempt in range(4):
        try:
            with tempfile.TemporaryDirectory(dir=WORKSPACES) as temp:
                staging = Path(temp) / "repo"
                staging.mkdir()
                fetch_source(repo, staging)
                if not any(staging.iterdir()):
                    raise ValueError(f"Empty repository: {repo}")
                staging.rename(target)
            return target
        except (requests.RequestException, subprocess.SubprocessError, tarfile.TarError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def build_split(split: str, rows: list[dict], repositories: dict[str, Path],
                rejected: list[dict]) -> list[dict]:
    output = []
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    for repo, repo_rows in sorted(by_repo.items()):
        root = repositories[repo]
        with tempfile.TemporaryDirectory(prefix="localization-validate-") as temp:
            scratch = Path(temp)
            for row in repo_rows:
                task_id = hashlib.sha256(row["instance_id"].encode()).hexdigest()[:16]
                try:
                    paths = patch_paths(row["patch"])
                    # Only touched files are needed for git apply. Validation
                    # never writes into the downloaded source snapshot.
                    for child in list(scratch.iterdir()):
                        if child.is_dir(): shutil.rmtree(child)
                        else: child.unlink()
                    for path in paths:
                        file = root / path
                        if file.is_file():
                            target = scratch / path
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(file, target)
                    apply_patch(scratch, row["patch"])
                except Exception as exc:
                    rejected.append({"split": split, "instance_id": row["instance_id"],
                                     "repo": repo, "reason": str(exc)})
                    continue
                if not any(c.get("file") for c in row["file_changes"]):
                    rejected.append({"split": split, "instance_id": row["instance_id"],
                                     "repo": repo, "reason": "missing localization labels"})
                    continue
                output.append({
                    "task_id": task_id,
                    "upstream_instance_id": row["instance_id"],
                    "repo": repo,
                    "workspace": str(root.relative_to(ROOT)),
                    "lazy_workspace": True,
                    "problem_statement": row["problem_statement"],
                    "patch": row["patch"],
                    "file_changes": row["file_changes"],
                    "split": split,
                })
        print(f"Validated {split}: {repo} ({len(repo_rows)} tasks)", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8, help="Concurrent repository downloads")
    args = parser.parse_args()
    WORKSPACES.mkdir(parents=True, exist_ok=True)
    TASKS.mkdir(parents=True, exist_ok=True)
    tables = {split: pq.read_table(DATA / f"{split}.parquet").to_pylist()
              for split in ("train", "validation")}
    repos = sorted({row["repo"] for rows in tables.values() for row in rows})
    repositories = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        pending = {pool.submit(download_repo, repo): repo for repo in repos}
        for index, future in enumerate(as_completed(pending), 1):
            repo = pending[future]
            repositories[repo] = future.result()
            print(f"[{index}/{len(repos)}] {repo}", flush=True)
    rejected: list[dict] = []
    built = {}
    for split, rows in tables.items():
        by_repo = defaultdict(list)
        for row in rows:
            by_repo[row['repo']].append(row)
        indexed = {}
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            pending = [pool.submit(build_split, split, group, repositories, rejected)
                       for group in by_repo.values()]
            for future in as_completed(pending):
                indexed.update({r['upstream_instance_id']: r for r in future.result()})
        built[split] = [indexed[r['instance_id']] for r in rows if r['instance_id'] in indexed]
    if rejected:
        raise ValueError(f"Rejected {len(rejected)} tasks, first: {rejected[0]}")
    with tempfile.TemporaryDirectory(dir=TASKS) as temp:
        for split, rows in built.items():
            output = Path(temp) / f"{split}.jsonl"
            with output.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        for output in Path(temp).iterdir():
            output.replace(TASKS / output.name)
    for split, rows in built.items():
        print(f"{split}: {len(rows)} tasks")


if __name__ == "__main__":
    main()
