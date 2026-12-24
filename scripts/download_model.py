#!/usr/bin/env python3
"""Download pinned model weights without importing torch or touching a GPU."""
import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, download

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def main():
    url = f"{ENDPOINT}/api/models/{MODEL}/tree/{REVISION}?recursive=true"
    with urlopen(Request(url, headers={"User-Agent": "code-localization-rl/0.1"}), timeout=30) as r:
        files = json.load(r)
    keep = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json", "model.safetensors.index.json", "LICENSE"}
    for info in files:
        name = info["path"]
        if name not in keep and not name.endswith(".safetensors"):
            continue
        expected = info.get("lfs", {}).get("oid")
        print(f"Preparing {name} ({info.get('size', 0):,} bytes)", flush=True)
        target = ROOT / "models/Qwen3-1.7B" / name
        try:
            download(f"{ENDPOINT}/{MODEL}/resolve/{REVISION}/{name}", target, expected)
        except RuntimeError:
            if not expected:
                raise
            # Mirror fallback is accepted only if it matches the pinned HF LFS SHA256.
            print(f"Using ModelScope mirror for {name}; pinned hash remains mandatory", flush=True)
            download(f"https://modelscope.cn/models/{MODEL}/resolve/master/{name}?download=true", target, expected)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
