"""Download SWE-smith and select the rows for each split in training order."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, download

REVISION = "b1e6864f1c847455ea64c7ebdb4164da2b902bb6"
URL = (f"https://huggingface.co/datasets/OpenHands/SWE-smith-py-code-search/resolve/"
       f"{REVISION}/data/train-00000-of-00001.parquet")
SHA256 = "df7d0f71b994d6dfed5fbf14ba648900f9b12f9d1b6cba459175d8a8276d2011"


def prepare_splits(data_dir: Path):
    import pyarrow.parquet as pq

    source = download(URL, data_dir / "swe_smith.parquet", SHA256)
    tasks = pq.read_table(source)
    indices = json.loads((ROOT / "configs/task_split.json").read_text(encoding="utf-8"))
    ordered = indices["train"] + indices["validation"]
    if (len(set(ordered)) != len(ordered) or min(ordered) < 0 or max(ordered) >= len(tasks)):
        raise ValueError("Overlapping or invalid task indices")
    for name in ("train", "validation"):
        part = tasks.take(indices[name])
        path = data_dir / f"{name}.parquet"
        tmp = path.with_suffix(".parquet.part")
        pq.write_table(part, tmp, compression="zstd")
        tmp.replace(path)
        print(f"{path} ({len(part):,} tasks)")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare_splits(ROOT / "data/raw")
