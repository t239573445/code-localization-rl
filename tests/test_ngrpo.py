"""NGRPO advantage tests on CPU and integration tests with veRL."""
from importlib.util import find_spec
import math
from pathlib import Path
import sys
import unittest

if find_spec("verl") is None or find_spec("liger_kernel") is None:
    raise unittest.SkipTest("NGRPO registration requires veRL and liger-kernel")

import numpy as np
import torch
from verl.trainer.ppo.core_algos import get_adv_estimator_fn, get_policy_loss_fn
from verl.workers.config import HFModelConfig


def setUpModule():
    # Let the model hook import the module, just as it does during training.
    model_path = Path(__file__).resolve().parents[1] / "models/Qwen3-1.7B"
    HFModelConfig(path=str(model_path), load_tokenizer=False, external_lib="src.ngrpo")


class TestNGRPO(unittest.TestCase):
    def advantages(self, scores, ids, mask=None):
        rewards = torch.zeros(len(scores), 3)
        rewards[:, -1] = torch.tensor(scores)
        mask = torch.ones_like(rewards) if mask is None else mask
        return get_adv_estimator_fn("ngrpo")(rewards, mask, np.array(ids))[0]

    def test_all_failed_has_negative_signal_and_all_perfect_has_none(self):
        adv = self.advantages([0.] * 8 + [3.] * 8, ['failed'] * 8 + ['perfect'] * 8)
        # augmented [0,...,0,3] has mean 1/3 and sample std 1.
        torch.testing.assert_close(adv[:8], torch.full((8, 3), -(1 / 3) / (1 + 1e-6)))
        self.assertEqual(torch.count_nonzero(adv[8:]).item(), 0)

    def test_grouping_partial_rewards_and_tool_masks(self):
        scores = [0., 3., 1., 2.]
        mask = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 0]])
        adv = self.advantages(scores, ['a', 'b', 'a', 'b'], mask)
        for rows, augmented in [([0, 2], [0., 1., 3.]), ([1, 3], [3., 2., 3.])]:
            mean = sum(augmented) / 3
            std = math.sqrt(sum((x - mean) ** 2 for x in augmented) / 2)
            for row in rows:
                expected = mask[row] * ((scores[row] - mean) / (std + 1e-6))
                torch.testing.assert_close(adv[row], expected)

    def test_invalid_group_or_reward_fails_before_update(self):
        for scores, ids in [([0.], ['a']), ([0., 4.], ['a', 'a']),
                            ([float('nan'), 0.], ['a', 'a'])]:
            with self.assertRaises(ValueError):
                self.advantages(scores, ids)


class TestNGRPOIntegration(unittest.TestCase):
    def test_asymmetric_clipping_gradient_and_no_hidden_dual_clip(self):
        from omegaconf import OmegaConf
        logp = torch.tensor([[math.log(x) for x in [1.5, .7, 1.1, 1.1, 4., 1.]]], requires_grad=True)
        advantages = torch.tensor([[1., -1., 1., -1., -1., 99.]])
        mask = torch.tensor([[1., 1., 1., 1., 1., 0.]])
        config = OmegaConf.create({'clip_ratio_low': .16, 'clip_ratio_high': .24})
        loss, metrics = get_policy_loss_fn("ngrpo")(torch.zeros_like(logp), logp, advantages, mask, config=config)
        self.assertAlmostEqual(loss.item(), (-1.24 + .84 - 1.1 + 1.1 + 4.) / 5, places=6)
        loss.backward()
        torch.testing.assert_close(logp.grad, torch.tensor([[0., 0., -1.1/5, 1.1/5, 4./5, 0.]]))
        self.assertAlmostEqual(metrics['actor/pg_clipfrac'], .4, places=6)

    def test_global_token_normalization_matches_microbatch_sum(self):
        from omegaconf import OmegaConf
        logp = torch.tensor([[.1, .2, .3], [.2, .1, 0.]], requires_grad=True)
        advantages = torch.tensor([[1., 1., 1.], [-1., -1., -1.]])
        mask = torch.tensor([[1., 1., 1.], [1., 0., 0.]])
        config = OmegaConf.create({'clip_ratio_low': .16, 'clip_ratio_high': .24,
                                   'global_batch_info': {'batch_num_tokens': 4, 'dp_size': 1}})
        def loss(a, b):
            return get_policy_loss_fn("ngrpo")(torch.zeros_like(logp[a:b]), logp[a:b],
                advantages[a:b], mask[a:b], config=config)[0]
        torch.testing.assert_close(loss(0, 2), loss(0, 1) + loss(1, 2))

    def test_model_hook_registers_both_functions_for_v1_dispatch(self):
        from omegaconf import OmegaConf
        from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
        from verl import DataProto

        module = sys.modules["src.ngrpo"]
        self.assertIn("src.memory_optimization", sys.modules)
        self.assertIs(get_adv_estimator_fn("ngrpo"), module.compute_ngrpo_outcome_advantage)
        self.assertIs(get_policy_loss_fn("ngrpo"), module.compute_policy_loss_ngrpo)
        data = DataProto.from_dict(tensors={'token_level_rewards': torch.zeros(8, 3),
                                           'response_mask': torch.ones(8, 3)},
                                   non_tensors={'uid': np.array(['prompt'] * 8)})
        result = compute_advantage_for_multi_trajectories(
            data, [f'prompt_{i}_0' for i in range(8)], 'ngrpo',
            config=OmegaConf.create({'ngrpo': {'max_reward': 3., 'virtual_samples': 1}}))
        self.assertTrue((result.batch['advantages'] < 0).all())
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
