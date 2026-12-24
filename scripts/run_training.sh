#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo 'Usage: bash scripts/run_training.sh --algorithm {grpo|gspo|gspo_standard|dapo|ngrpo} [Hydra overrides ...]'
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --algorithm) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; algorithm="$2"; shift 2 ;;
    --algorithm=*) algorithm="${1#*=}"; shift ;;
    *) usage >&2; exit 2 ;;
esac
for arg in "$@"; do
    case "$arg" in
        --algorithm|--algorithm=*|--multirun|-m) usage >&2; exit 2 ;;
    esac
done
# GSPO and group-relative advantages without std normalization are the YAML defaults.
settings=()
case "$algorithm" in
    gspo) ;;
    gspo_standard) settings+=(algorithm.norm_adv_by_std_in_grpo=true) ;;
    grpo|dapo)
        settings=(
            actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
            actor_rollout_ref.actor.loss_agg_mode=token-mean
            actor_rollout_ref.actor.clip_ratio_low=0.2
        )
        if [[ "$algorithm" == grpo ]]; then
            settings+=(actor_rollout_ref.actor.clip_ratio_high=0.2)
        else
            settings+=(
                actor_rollout_ref.actor.clip_ratio_high=0.28
                algorithm.filter_groups.enable=true
                algorithm.filter_groups.metric=reward
                algorithm.filter_groups.max_num_gen_batches=8
                algorithm.filter_groups.max_inflight_gen_batches=1
                data.gen_batch_size=1
            )
        fi
        ;;
    ngrpo)
        settings=(
            algorithm.adv_estimator=ngrpo
            algorithm.norm_adv_by_std_in_grpo=true
            actor_rollout_ref.model.external_lib=src.ngrpo
            actor_rollout_ref.actor.policy_loss.loss_mode=ngrpo
            actor_rollout_ref.actor.loss_agg_mode=token-mean
            actor_rollout_ref.actor.clip_ratio_low=0.16
            actor_rollout_ref.actor.clip_ratio_high=0.24
            +algorithm.ngrpo.max_reward=3.0
            +algorithm.ngrpo.virtual_samples=1
            algorithm.filter_groups.enable=false
        )
        ;;
    *) usage >&2; exit 2 ;;
esac

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LOCALIZATION_PROJECT_DIR="$PROJECT_DIR"
export LOCALIZATION_RUN_DIR="${LOCALIZATION_RUN_DIR:-$PROJECT_DIR/runs/algorithm_comparison/$algorithm}"
export VERL_FILE_LOGGER_PATH="$LOCALIZATION_RUN_DIR/metrics-$$.jsonl"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$(nproc)}"
# Ray may schedule across all 32 logical CPUs. Limit each process's BLAS pool
# to avoid multiplying 32 threads by every Ray worker.
export OMP_NUM_THREADS="${LOCALIZATION_OMP_THREADS:-4}"
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export RAY_ADDRESS=local
exec "${LOCALIZATION_PYTHON:-python}" -m src.train "${settings[@]}" "$@"
