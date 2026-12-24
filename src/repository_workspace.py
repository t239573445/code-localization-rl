"""Private task mutations over read-only source snapshots."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def patch_paths(patch: str) -> list[str]:
    """Include old and new names, so additions, deletions and renames are isolated."""
    paths = set()
    for line in patch.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            name = line[6:].split("\t", 1)[0]
            path = Path(name)
            if path.is_absolute() or any(p in {"..", ".git"} for p in path.parts):
                raise ValueError(f"Unsafe patch path: {name}")
            paths.add(name)
    if patch and not paths:
        raise ValueError("Patch has no supported file paths")
    return sorted(paths)


def apply_patch(root: Path, patch: str) -> None:
    result = subprocess.run(["git", "apply", "--whitespace=nowarn"],
                            input=patch, text=True, cwd=root,
                            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.resolve().parent)},
                            capture_output=True, timeout=90)
    if result.returncode:
        raise ValueError(f"Patch failed: {result.stderr[:1000]}")


@dataclass
class _SearchResult:
    lock: threading.Lock = field(default_factory=threading.Lock)
    body: str | None = None


class PrivateWorkspace:
    def __init__(self, source: Path, patch: str, parent: Path):
        self._searches: dict[tuple[str, str, int], _SearchResult] = {}
        self._search_lock = threading.Lock()
        self._temporary = tempfile.TemporaryDirectory(prefix=".localization-rollout-", dir=parent)
        self.path = Path(self._temporary.name) / "repo"
        try:
            shutil.copytree(source, self.path, copy_function=os.link,
                            ignore=shutil.ignore_patterns(".git", ".*_source.json", "__pycache__"))
            # Break links before applying a patch. The original snapshots and
            # other live rollouts must never be modified, even on interruption.
            for relative in patch_paths(patch):
                target = self.path / relative
                if target.is_file():
                    contents, mode = target.read_bytes(), target.stat().st_mode
                    target.unlink()
                    target.write_bytes(contents)
                    target.chmod(mode)
            if patch:
                apply_patch(self.path, patch)
        except BaseException:
            self._temporary.cleanup()
            raise

    def cached_search(self, key: tuple[str, str, int], compute: Callable[[], str]) -> str:
        """Share successful search bodies only for the lifetime of this patched tree."""
        with self._search_lock:
            entry = self._searches.get(key)
            if entry is None:
                entry = _SearchResult()
                if len(self._searches) < 64:
                    self._searches[key] = entry
        # Unrelated queries can run concurrently. A failed lookup leaves no result.
        with entry.lock:
            if entry.body is None:
                entry.body = compute()
            return entry.body


class WorkspaceManager:
    """Share an immutable patched tree only between rollouts of the same task.

    Environments own strong references; the weak cache releases a tree after
    the last environment switches tasks. Each process gets private directories.
    """
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.RLock()
        self._cache = weakref.WeakValueDictionary()

    def acquire(self, task: dict) -> PrivateWorkspace:
        source = (self.root / task["workspace"]).resolve()
        parent = (self.root / "data/workspaces").resolve()
        if not source.is_relative_to(parent) or not source.is_dir():
            raise ValueError(f"Invalid source workspace: {source}")
        key = (str(source), task["task_id"], task.get("patch_sha256", task.get("patch", "")))
        with self._lock:
            workspace = self._cache.get(key)
            if workspace is None:
                workspace = PrivateWorkspace(source, task.get("patch", ""), parent)
                self._cache[key] = workspace
            return workspace
