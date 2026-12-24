from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def rg_binary() -> str | None:
    local = ROOT / ".venv/bin/rg"
    return str(local) if local.is_file() else shutil.which("rg")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def download(url: str, target: Path, sha256: str | None = None) -> Path:
    """Download resumably; validate a supplied upstream hash before atomic rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (sha256 is None or digest(target) == sha256):
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(4):
        offset = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "code-localization-rl/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=40) as response:
                resumed = offset and response.status == 206
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Invalid download range")
                remaining = int(response.headers.get("Content-Length", 0))
                if shutil.disk_usage(target.parent).free < remaining:
                    raise OSError("Insufficient disk space for download")
                with tmp.open("ab" if resumed else "wb") as f:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        f.write(block)
                        remaining -= len(block)
            if remaining > 0:
                raise ConnectionError(f"Incomplete download: {target.name}")
            if sha256 and digest(tmp) != sha256:
                tmp.unlink()
                raise ValueError(f"SHA256 mismatch: {target.name}")
            tmp.replace(target)
            return target
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Download failed: {target.name}: {type(exc).__name__}") from exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("Unreachable download state")
