import json
from types import SimpleNamespace

import pytest

from src.checkpoints import (
    CheckpointCallback, REQUIRED_FILES, checkpoint_complete, latest_complete_checkpoint,
)


def make_checkpoint(root, step):
    folder = root / f"global_step_{step}"
    for name in REQUIRED_FILES:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test-checkpoint")
    return folder


def callback(root):
    return CheckpointCallback(SimpleNamespace(trainer=SimpleNamespace(default_local_dir=root)))


def test_only_committed_complete_checkpoints_are_resumed(tmp_path):
    one = make_checkpoint(tmp_path, 1)
    (one / "complete.tmp").write_text("interrupted marker write")
    callback(tmp_path).on_save(trainer=None, global_step=1, checkpoint_dir=one)
    two = make_checkpoint(tmp_path, 2)
    assert latest_complete_checkpoint(tmp_path) == one
    (two / "complete.json").write_text(json.dumps({"step": 2, "files": {}}))
    assert latest_complete_checkpoint(tmp_path) == one
    callback(tmp_path).on_save(trainer=None, global_step=2, checkpoint_dir=two)
    assert latest_complete_checkpoint(tmp_path) == two
    (two / "actor/optim_world_size_1_rank_0.pt").write_bytes(b"truncated")
    assert latest_complete_checkpoint(tmp_path) == one
    (one / "data.pt").unlink()
    assert latest_complete_checkpoint(tmp_path) is None


def test_keep_last_two_complete_checkpoints(tmp_path):
    for step in (1, 2):
        callback(tmp_path).on_save(trainer=None, global_step=step,
                                   checkpoint_dir=make_checkpoint(tmp_path, step))
    three = make_checkpoint(tmp_path, 3)
    callback(tmp_path).on_save(trainer=None, global_step=3, checkpoint_dir=three)
    assert checkpoint_complete(three)
    assert checkpoint_complete(tmp_path / "global_step_2")
    assert not (tmp_path / "global_step_1").exists()
    assert json.loads((tmp_path / "status.json").read_text())["committed_step"] == 3


def test_partial_save_never_prunes_previous_checkpoint(tmp_path):
    one = make_checkpoint(tmp_path, 1)
    callback(tmp_path).on_save(trainer=None, global_step=1, checkpoint_dir=one)
    three = make_checkpoint(tmp_path, 3)
    (three / "data.pt").unlink()
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        callback(tmp_path).on_save(trainer=None, global_step=3, checkpoint_dir=three)
    assert checkpoint_complete(one)
    assert not (three / "complete.json").exists()
