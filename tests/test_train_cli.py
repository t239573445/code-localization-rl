"""Exercise the real launch script without importing a GPU runtime."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/run_training.sh"


def run(tmp_path, *args):
    capture = tmp_path / "capture"
    capture.write_text('#!/bin/bash\nprintf "%s\\n" "$LOCALIZATION_RUN_DIR" "$@"\n')
    capture.chmod(0o700)
    env = dict(os.environ, LOCALIZATION_PYTHON=str(capture))
    env.pop("LOCALIZATION_RUN_DIR", None)
    return subprocess.run(["bash", str(LAUNCH), *args], text=True, capture_output=True, env=env)


@pytest.mark.parametrize("algorithm", ["grpo", "gspo", "gspo_standard", "dapo", "ngrpo"])
def test_one_run(tmp_path, algorithm):
    p = run(tmp_path, "--algorithm", algorithm, "trainer.test_freq=100")
    assert p.returncode == 0, p.stderr
    path, flag, module, *args = p.stdout.splitlines()
    assert Path(path) == ROOT / "runs/algorithm_comparison" / algorithm
    assert (flag, module) == ("-m", "src.train")
    assert args[-1] == "trainer.test_freq=100"
    opts = dict(arg.split("=", 1) for arg in args)
    assert (opts.get("algorithm.filter_groups.enable") == "true") == (algorithm == "dapo")
    assert (opts.get("algorithm.adv_estimator") == "ngrpo") == (algorithm == "ngrpo")
    assert opts.get("actor_rollout_ref.model.external_lib", "src.memory_optimization") == (
        "src.ngrpo" if algorithm == "ngrpo" else "src.memory_optimization"
    )
    if algorithm in {"gspo", "gspo_standard"}:
        assert (opts.get("algorithm.norm_adv_by_std_in_grpo") == "true") == (algorithm == "gspo_standard")
        assert "actor_rollout_ref.actor.policy_loss.loss_mode" not in opts
    else:
        assert opts["actor_rollout_ref.actor.policy_loss.loss_mode"] == (
            "ngrpo" if algorithm == "ngrpo" else "vanilla")


@pytest.mark.parametrize("args", [(), ("--algorithm", "all"), ("--algorithm", "dapo", "--algorithm", "grpo"),
                                  ("--algorithm=grpo", "-m")])
def test_reject_invalid_selection(tmp_path, args):
    assert run(tmp_path, *args).returncode == 2

