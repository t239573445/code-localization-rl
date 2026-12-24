"""Record complete checkpoints for automatic resume and prune older saves."""
import json
import os
import shutil
import time
from pathlib import Path

REQUIRED_FILES = {
    "data.pt", "actor/model_world_size_1_rank_0.pt",
    "actor/optim_world_size_1_rank_0.pt", "actor/extra_state_world_size_1_rank_0.pt",
    "actor/fsdp_config.json", "actor/huggingface/config.json",
}


def checkpoint_complete(folder):
    folder = Path(folder)
    try:
        record = json.loads((folder / "complete.json").read_text())
        if record["step"] != int(folder.name.removeprefix("global_step_")):
            return False
        files = record["files"]
        return REQUIRED_FILES <= files.keys() and all(
            not Path(name).is_absolute() and ".." not in Path(name).parts
            and size > 0 and (folder / name).stat().st_size == size
            for name, size in files.items()
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def latest_complete_checkpoint(run_dir):
    complete = []
    for folder in Path(run_dir).glob("global_step_*"):
        if checkpoint_complete(folder):
            complete.append((int(folder.name.removeprefix("global_step_")), folder))
    return max(complete)[1] if complete else None


def write_status(run_dir, **fields):
    target = Path(run_dir) / "status.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".status-{os.getpid()}.tmp")
    temp.write_text(json.dumps({**fields, "updated_at": time.time()}, indent=2) + "\n")
    temp.replace(target)


class CheckpointCallback:
    def __init__(self, config):
        self.run_dir = Path(config.trainer.default_local_dir)

    def on_save(self, *, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise RuntimeError("Training requires synchronous checkpoint commits")
        marker = Path(checkpoint_dir) / "complete.json"
        temp = marker.with_suffix(".tmp")
        files = {str(p.relative_to(checkpoint_dir)): p.stat().st_size
                 for p in Path(checkpoint_dir).rglob("*") if p.is_file() and p not in (marker, temp)}
        if not REQUIRED_FILES <= files.keys() or any(files[name] <= 0 for name in REQUIRED_FILES):
            raise RuntimeError("Refusing to commit an incomplete checkpoint")
        temp.write_text(json.dumps({"step": global_step, "time": time.time(), "files": files}) + "\n")
        temp.replace(marker)
        for old in self.run_dir.glob("global_step_*"):
            if old.is_dir() and int(old.name.rsplit("_", 1)[1]) < global_step - 1:
                shutil.rmtree(old)
        write_status(self.run_dir, status="training", committed_step=global_step, checkpoint=str(checkpoint_dir))
