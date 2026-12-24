"""NGRPO core, following nangongrui-ngr/NGRPO at e7a380415a64.

See docs/ngrpo.md for source and adaptation details.
"""
from collections import defaultdict
import math

import torch
from verl.trainer.ppo.core_algos import agg_loss, register_adv_est, register_policy_loss
from verl.utils.torch_functional import masked_mean

from . import memory_optimization  # noqa: F401  Install the same memory hooks as the other algorithms.


@register_adv_est("ngrpo")
@torch.no_grad()
def compute_ngrpo_outcome_advantage(token_level_rewards, response_mask, index,
                                   config=None, epsilon=1e-6, **kwargs):
    options = config.get("ngrpo", {}) if config is not None else {}
    max_reward = float(options.get("max_reward", 3.0))
    count = options.get("virtual_samples", 1)
    if not math.isfinite(max_reward) or max_reward <= 0:
        raise ValueError("NGRPO max_reward must be finite and positive")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("NGRPO virtual_samples must be a positive integer")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("NGRPO epsilon must be finite and positive")
    if token_level_rewards.ndim != 2 or response_mask.shape != token_level_rewards.shape:
        raise ValueError("NGRPO expects matching [batch, response_length] tensors")
    if len(index) != token_level_rewards.shape[0]:
        raise ValueError("NGRPO requires one prompt uid per response")
    # Outcome rewards can reside at the final trajectory position, including a
    # tool position. Sum the outcome first; mask only the training advantages.
    scores = token_level_rewards.float().sum(-1)
    if not torch.isfinite(scores).all() or (scores > max_reward + 1e-5).any():
        raise ValueError("NGRPO received non-finite reward or reward above max_reward")
    groups = defaultdict(list)
    for row, uid in enumerate(index):
        groups[uid].append(row)
    calibrated = torch.empty_like(scores)
    for rows in groups.values():
        if len(rows) < 2:
            raise ValueError("NGRPO needs at least two real responses per prompt")
        augmented = torch.cat((scores[rows], scores.new_full((count,), max_reward)))
        # The released implementation uses torch.std's sample correction (1).
        calibrated[rows] = (scores[rows] - augmented.mean()) / (augmented.std(correction=1) + epsilon)
    advantages = calibrated.unsqueeze(-1) * response_mask
    return advantages, advantages


@register_policy_loss("ngrpo")
def compute_policy_loss_ngrpo(old_log_prob, log_prob, advantages, response_mask,
                             loss_agg_mode="token-mean", config=None,
                             rollout_is_weights=None):
    """Author-code PPO clipping, without verl vanilla's extra dual clip."""
    low, high = float(config.clip_ratio_low), float(config.clip_ratio_high)
    if not 0 < low < 1 or high <= 0:
        raise ValueError("Invalid NGRPO clipping boundaries")
    # Match current verl's overflow guard; no effect within ordinary ratios.
    log_ratio = (log_prob - old_log_prob).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    raw = -advantages * ratio
    clipped = -advantages * ratio.clamp(1 - low, 1 + high)
    losses = torch.maximum(raw, clipped)
    if rollout_is_weights is not None:
        losses = losses * rollout_is_weights
    loss = agg_loss(losses, response_mask, loss_agg_mode, **config.get("global_batch_info", {}))
    return loss, {
        "actor/pg_clipfrac": masked_mean((clipped > raw).float(), response_mask).detach().item(),
        "actor/ppo_kl": masked_mean(-log_ratio, response_mask).detach().item(),
        "actor/pg_clipfrac_lower": 0.0,
    }
