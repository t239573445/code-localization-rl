# NGRPO for repository-level fault localization

## Sources and scope

- Paper: [NGRPO: Negative-enhanced Group Relative Policy Optimization](https://arxiv.org/abs/2509.18851), sections 4.1–4.2.
- Author repository: [nangongrui-ngr/NGRPO](https://github.com/nangongrui-ngr/NGRPO), branch `ngr`, pinned commit `e7a380415a64cd8ac102504c38a5f86069022f35`.
- Reference advantage/loss: [`verl/trainer/ppo/core_algos.py`](https://github.com/nangongrui-ngr/NGRPO/blob/e7a380415a64cd8ac102504c38a5f86069022f35/verl/trainer/ppo/core_algos.py).
- Reference parameters: [`train_qwen2.5-math-7b_ngrpo.sh`](https://github.com/nangongrui-ngr/NGRPO/blob/e7a380415a64cd8ac102504c38a5f86069022f35/train_scripts/train_qwen2.5-math-7b_ngrpo.sh).

[The implementation](../src/ngrpo.py) registers the advantage estimator and
policy loss for the Qwen3-1.7B localization experiment. Select it with
`bash scripts/run_training.sh --algorithm ngrpo` from the project root.

## Algorithm decisions

For each prompt's 8 real trajectories, append one virtual reward of 3 when
computing the mean and standard deviation. The environment reward remains
file F1 + module F1 + function F1, with maximum 3. The virtual sample has no
tokens and is never generated or trained as a trajectory.

Each real trajectory receives `(reward - augmented_mean) / (augmented_std + 1e-6)`.
Use the author's `torch.std` sample correction of 1. The paper's equation (6)
instead writes a population standard deviation; this implementation explicitly
follows the public code. For 8 zero rewards plus a virtual 3, the real advantages
are approximately -1/3, whereas existing GRPO gives zero. All-perfect groups
have zero advantage. Partial rewards remain continuous; no binarization.

The loss uses token-level ratios with lower clip 0.16 and upper clip 0.24,
`max(-A * ratio, -A * clipped_ratio)`, aggregated by token mean as in the author
code. It does not use GSPO sequence ratios or current verl vanilla's extra dual
clip. The negative branch printed in paper equation (8) differs from the public
code; the public code's PPO objective is used. Current verl's log-ratio stability
guard [-20,20], global token normalization and response mask are retained.
Tool observations and padding receive no policy gradient. The environment returns
one complete trajectory per rollout, compatible with verl V1's generic
advantage-estimator dispatch.

The author's launch script additionally drops all-correct groups. Here those
groups remain with zero advantage to preserve the existing fixed batch/data
schedule. This is a documented departure from that auxiliary sampling setting.
Do not enable the current DAPO zero-variance filter: it would discard the
all-failed groups that NGRPO is designed to learn from. NGRPO uses standard
deviation normalization; the three existing comparisons had it disabled.
Consequently this compares algorithm configurations, not an isolated ablation
of virtual samples or clipping.
