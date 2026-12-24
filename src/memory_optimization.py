"""Fused Q/K norms and activation offload only for long training sequences.

Loaded through verl's model.external_lib hook. Installed packages are untouched.
"""
from functools import wraps
from contextlib import contextmanager
import json
import os

import torch
from liger_kernel.transformers import monkey_patch as liger_patch


class LargeActivationFilter:
    def __init__(self, min_bytes):
        from verl.utils.activation_offload import FSDPParameterFilter
        self.parameters = FSDPParameterFilter()
        self.min_bytes = min_bytes

    def update_model_parameters(self, module):
        self.parameters.update_model_parameters(module)

    def __call__(self, tensor):
        return (tensor.numel() * tensor.element_size() >= self.min_bytes
                and self.parameters(tensor))


class LengthGatedActivationOffload:
    """Keep the ordinary forward methods for every non-offloaded sample.

    The gate sees packed input_ids, including prompt, generation and tool replies.
    No saved-tensor hooks, copies, or CUDA synchronization run on the short path.
    Backward uses verl's async offload handler; activation recomputation stays off.
    """
    def __init__(self, model, layers, threshold_tokens, min_tensor_bytes, activation_bytes_per_token=0,
                 max_offload_layers=None):
        from verl.utils.activation_offload import ActivationHandler, get_activation_offload_context
        if len(layers) < 3 or threshold_tokens < 1:
            raise ValueError("Length-gated offload needs >=3 layers and a positive token threshold")
        self.enabled = True
        self.threshold_tokens = threshold_tokens
        self.min_tensor_bytes = min_tensor_bytes
        self.activation_bytes_per_token = activation_bytes_per_token
        self.last_tokens = 0
        self.last_offloaded = False
        self.train_samples = 0
        self.offloaded_samples = 0
        self.allocator_settings_before = None
        allocator = torch.cuda.memory._snapshot()["allocator_settings"]
        # The parser retains pinned settings when a key is omitted. Restore
        # them explicitly. An unset limit is represented by SIZE_MAX; a limit
        # above physical RAM is equivalent for this process without relying
        # on unsigned overflow in the parser.
        unlimited_mb = max(65536, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024**2 + 1)
        restore = []
        for field, option in (("max_round_threshold", "pinned_max_round_threshold_mb"),
                              ("max_cached_size", "pinned_max_cached_size_mb")):
            value = allocator[field]
            restore.append(f"{option}:{value // 1024**2 if value >= 0 else unlimited_mb}")
        self.normal_allocator_settings = ",".join(filter(None, [
            torch._C._accelerator_getAllocatorSettings(), *restore]))
        torch._C._accelerator_setAllocatorSettings(self.normal_allocator_settings)
        self.filter = LargeActivationFilter(min_tensor_bytes)
        count = min(len(layers) - 1, max_offload_layers or len(layers) - 1)
        context, sync_func = get_activation_offload_context(count, len(layers), self.filter)
        self.context = context
        handler = ActivationHandler(context, sync_func, self.filter, enable_ckpt=False)
        self.originals = [(layer, layer.forward) for layer in layers]
        self.wrapped = []
        for layer, original in self.originals:
            def offloaded_forward(*args, _layer=layer, _original=original, **kwargs):
                handler.pre_forward(_layer)
                try:
                    return handler.forward(_layer, _original, *args, **kwargs)
                finally:
                    handler.post_forward(_layer)
            self.wrapped.append((layer, offloaded_forward))
        original_forward = model.forward
        self.original_forward = original_forward

        @wraps(original_forward)
        def gated_forward(*args, **kwargs):
            training = model.training and torch.is_grad_enabled()
            ids = kwargs.get("input_ids", args[0] if args else None)
            tokens = ids.numel() if ids is not None else 0
            offload = self.enabled and training and tokens > self.threshold_tokens
            self.last_tokens, self.last_offloaded = tokens, offload
            if training:
                self.train_samples += 1
                self.offloaded_samples += int(offload)
            if not offload:
                return original_forward(*args, **kwargs)
            # A fixed byte cutoff alone misses hidden-state tensors immediately
            # below its boundary (e.g. 16,383 tokens). Include hidden-sized
            # activations consistently, while keeping the 64 MiB upper cutoff.
            self.filter.min_bytes = min(self.min_tensor_bytes, tokens * self.activation_bytes_per_token) \
                if self.activation_bytes_per_token else self.min_tensor_bytes
            state = context.offload_handler
            if state.current_group != 0 or state.tensor_tag_to_state or state.group_offload_mapping:
                raise RuntimeError("Previous long-sample backward did not finish")
            if self.allocator_settings_before is not None:
                raise RuntimeError("Previous long-sample allocator policy was not restored")
            self.allocator_settings_before = self.normal_allocator_settings
            # Exact-size pinned blocks must not enter power-of-two cache buckets:
            # this Torch version's free-list lookup does not recheck block size.
            torch._C._accelerator_setAllocatorSettings(
                ",".join(filter(None, [self.allocator_settings_before,
                    "pinned_max_round_threshold_mb:1,pinned_max_cached_size_mb:1"])))
            for layer, forward in self.wrapped:
                layer.forward = forward
            try:
                return original_forward(*args, **kwargs)
            finally:
                for layer, forward in self.originals:
                    layer.forward = forward

        model.forward = gated_forward

    def finish_backward(self):
        if self.allocator_settings_before is None:
            return
        self.context.offload_handler.h2d_stream.synchronize()
        torch.accelerator.empty_host_cache()
        torch._C._accelerator_setAllocatorSettings(self.allocator_settings_before)
        self.allocator_settings_before = None


def install_length_gate():
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine, FSDPEngineWithLMHead
    from verl.utils.fsdp_utils import FSDPModule

    original_build = FSDPEngine._build_fsdp_module
    if not getattr(original_build, "_localization_length_gate", False):
        @wraps(original_build)
        def build_with_gate(self, module):
            overrides = self.model_config.override_config
            threshold = int(overrides.get("localization_offload_threshold_tokens", 0))
            if threshold > 0:
                if self.model_config.enable_gradient_checkpointing or self.model_config.enable_activation_offload:
                    raise ValueError("Length gate requires global checkpointing and activation offload disabled")
                if self.engine_config.strategy != "fsdp2" or not self.use_remove_padding:
                    raise ValueError("Length gate requires FSDP2 and packed sequences")
            module = original_build(self, module)
            if threshold > 0:
                layers = []
                def collect(parent):
                    for child in parent.children():
                        if isinstance(child, FSDPModule):
                            if not isinstance(child, torch.nn.Embedding):
                                layers.append(child)
                        else:
                            collect(child)
                collect(module)
                module._activation_offload_gate = LengthGatedActivationOffload(
                    module, layers, threshold, int(overrides["localization_offload_min_tensor_bytes"]),
                    int(self.model_config.hf_config.hidden_size)
                    * torch.empty((), dtype=self._autocast_dtype).element_size(),
                    max_offload_layers=int(overrides.get("localization_offload_max_layers", len(layers) - 1)))
            return module
        build_with_gate._localization_length_gate = True
        FSDPEngine._build_fsdp_module = build_with_gate

    original_step = FSDPEngineWithLMHead.forward_step
    if not getattr(original_step, "_localization_length_gate", False):
        @wraps(original_step)
        def step_with_stats(self, *args, **kwargs):
            result = original_step(self, *args, **kwargs)
            gate = getattr(self.module, "_activation_offload_gate", None)
            forward_only = kwargs.get("forward_only", args[2] if len(args) > 2 else False)
            if gate is not None and not forward_only:
                result[1]["metrics"]["memory/offloaded_fraction"] = float(gate.last_offloaded)
                result[1]["metrics"]["memory/train_sequence_tokens"] = float(gate.last_tokens)
            return result
        step_with_stats._localization_length_gate = True
        FSDPEngineWithLMHead.forward_step = step_with_stats

    original_sync = FSDPEngine._gradient_sync_context
    if not getattr(original_sync, "_localization_length_gate", False):
        @contextmanager
        def sync_and_release_long_sample(self, **kwargs):
            gate = getattr(self.module, "_activation_offload_gate", None)
            previous = gate.offloaded_samples if gate else 0
            with original_sync(self, **kwargs):
                yield
            if gate is not None and gate.offloaded_samples > previous:
                # Saved activations have been consumed by backward. Free only
                # unused pinned allocations; keep live model/optimizer buffers.
                # This branch never runs for an ordinary sample.
                gate.finish_backward()
                print(json.dumps({"event": "long_sample_offload_complete", "tokens": gate.last_tokens,
                                  "offloaded_samples": gate.offloaded_samples,
                                  "pinned_cache_released": True}), flush=True)
        sync_and_release_long_sample._localization_length_gate = True
        FSDPEngine._gradient_sync_context = sync_and_release_long_sample


def install():
    original_apply = liger_patch._apply_liger_kernel_to_instance
    if not getattr(original_apply, "_localization_qk_norms", False):
        @wraps(original_apply)
        def apply_with_qk_norms(model, *args, **kwargs):
            result = original_apply(model, *args, **kwargs)
            if model.config.model_type == "qwen3":
                base = getattr(model, model.base_model_prefix, model)
                for layer in base.layers:
                    for name in ("q_norm", "k_norm"):
                        norm = getattr(layer.self_attn, name, None)
                        if norm is not None:
                            liger_patch._patch_rms_norm_module(norm)
            return result

        apply_with_qk_norms._localization_qk_norms = True
        liger_patch._apply_liger_kernel_to_instance = apply_with_qk_norms
    install_length_gate()


install()
