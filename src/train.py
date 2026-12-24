"""Use the installed verl trainer, with local shutdown and checkpoint status."""
import hydra
import ray
from omegaconf import OmegaConf

from .checkpoints import latest_complete_checkpoint, write_status


@hydra.main(config_path="../configs", config_name="training", version_base=None)
def main(config):
    from pathlib import Path
    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_dir = Path(config.trainer.default_local_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = latest_complete_checkpoint(run_dir)
    if config.trainer.resume_mode == "auto":
        if latest:
            config.trainer.resume_mode = "resume_path"
            config.trainer.resume_from_path = str(latest)
        else:
            config.trainer.resume_mode = "disable"
    if config.trainer.resume_mode == "resume_path":
        # Baseline is measured once from the base model; resuming should not
        # re-run it after each restart.
        config.trainer.val_before_train = False
        if latest and int(latest.name.removeprefix("global_step_")) >= config.trainer.total_training_steps and config.trainer.test_freq > 0:
            # The final checkpoint is written before validation. If validation
            # was interrupted, resuming must finish it before declaring success.
            config.trainer.val_before_train = True
            config.trainer.val_only = True
    OmegaConf.save(config, run_dir / "resolved_config.yaml", resolve=True)
    committed = {"committed_step": int(latest.name.removeprefix("global_step_")), "checkpoint": str(latest)} if latest else {"committed_step": 0}
    write_status(run_dir, status="starting", **committed)
    try:
        run_ppo(config, task_runner_class=TaskRunnerV1)
        latest = latest_complete_checkpoint(run_dir)
        write_status(run_dir, status="completed", committed_step=int(latest.name.removeprefix("global_step_")) if latest else 0,
                     checkpoint=str(latest) if latest else None)
    except Exception as exc:
        latest = latest_complete_checkpoint(run_dir)
        write_status(run_dir, status="failed", error=str(exc),
                     committed_step=int(latest.name.removeprefix("global_step_")) if latest else 0,
                     checkpoint=str(latest) if latest else None)
        raise
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
