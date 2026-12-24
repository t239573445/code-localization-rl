"""CPU checks for the project-local memory plugin."""
import unittest
from importlib.util import find_spec
from unittest.mock import Mock
from types import SimpleNamespace

if find_spec("verl") is None or find_spec("liger_kernel") is None:
    raise unittest.SkipTest("Requires veRL and liger-kernel")

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from liger_kernel.transformers import monkey_patch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from src.memory_optimization import install


class TestMemoryPolicy(unittest.TestCase):
    def test_qk_patch_preserves_weights_and_disables_no_checkpoint_flag(self):
        first = monkey_patch._apply_liger_kernel_to_instance
        install()
        self.assertIs(monkey_patch._apply_liger_kernel_to_instance, first)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=128,
            intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=64))
        original = {k: v.clone() for k, v in model.state_dict().items()}
        monkey_patch._apply_liger_kernel_to_instance(model, fused_linear_cross_entropy=False, swiglu=True)
        for layer in model.model.layers:
            self.assertIs(layer.self_attn.q_norm.forward.__func__, LigerRMSNorm.forward)
            self.assertIs(layer.self_attn.k_norm.forward.__func__, LigerRMSNorm.forward)
        self.assertFalse(model.is_gradient_checkpointing)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_only_completed_long_samples_release_pinned_cache(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
        gate = SimpleNamespace(offloaded_samples=0, last_tokens=8192, finish_backward=Mock())
        engine = SimpleNamespace(module=SimpleNamespace(_activation_offload_gate=gate),
                                 engine_config=SimpleNamespace(use_no_sync_for_gradient_accumulation=False))
        with FSDPEngine._gradient_sync_context(engine, is_last_micro_batch=True):
            pass
        gate.finish_backward.assert_not_called()
        with FSDPEngine._gradient_sync_context(engine, is_last_micro_batch=True):
            gate.offloaded_samples += 1
            gate.finish_backward.assert_not_called()
        gate.finish_backward.assert_called_once()


if __name__ == "__main__":
    unittest.main()
