# SPDX-License-Identifier: Apache-2.0
"""
Runtime Monkey Patch for vLLM (v0.33.0 - v0.35.0+): `--enable-lora` Compatibility
for Quantized `embed_tokens` and `lm_head`.

Why This Is Needed:
    vLLM's `VocabParallelEmbeddingWithLoRA` and `from_layer_logits_processor` assume
    `embed_tokens` and `lm_head` expose an unquantized `.weight` attribute. When
    those layers are quantized via INC/Marlin (`.qweight` / `.scales`) or
    `compressed-tensors` (`.weight_packed` / `.weight_scale`), LoRA initialization
    raises `AttributeError: ... has no attribute 'weight'`.

Implementation:
    Installs a lazy `sys.meta_path` import hook (`_QuantizedLoraFinder`) targeting
    `vllm.lora.layers.vocab_parallel_embedding` and `vllm.lora.utils`, incurring zero
    import or runtime overhead when `--enable-lora` is not active.

Note:
    In vLLM `0.35.0rc1`, `--enable-lora` is rejected upstream when `--moe-backend=humming`
    is selected, so this patch applies to Marlin or non-Humming MoE backends.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import sys
from typing import Any


def _patch_vocab_embedding(mod: Any) -> None:
    """Support `.qweight` (INC/Marlin) and `.weight_packed` (compressed-tensors) in `VocabParallelEmbeddingWithLoRA`."""
    import torch
    from vllm.lora.layers.utils import _get_lora_device

    cls = getattr(mod, "VocabParallelEmbeddingWithLoRA", None)
    if cls is None or getattr(cls, "_quantized_lora_patched", False):
        return

    orig_create = cls.create_lora_weights

    @functools.wraps(orig_create)
    def _patched_create_lora_weights(self, max_loras, lora_config, model_config=None):
        if hasattr(self.base_layer, "weight"):
            return orig_create(self, max_loras, lora_config, model_config)
        dev = _get_lora_device(self.base_layer)
        self.lora_a_stacked = torch.zeros(
            (max_loras, self.base_layer.org_vocab_size, lora_config.max_lora_rank),
            dtype=lora_config.lora_dtype,
            device=dev,
        )
        self.lora_b_stacked = torch.zeros(
            (max_loras, 1, self.base_layer.embedding_dim, lora_config.max_lora_rank),
            dtype=lora_config.lora_dtype,
            device=dev,
        )
        self.lora_a_stacked_2d = self.lora_a_stacked.view(
            self.lora_a_stacked.shape[0] * self.lora_a_stacked.shape[1],
            self.lora_a_stacked.shape[2],
        )

    @property
    def _patched_weight(self):
        if hasattr(self.base_layer, "weight"):
            return self.base_layer.weight
        if hasattr(self.base_layer, "qweight"):
            return self.base_layer.qweight
        return self.base_layer.weight_packed

    cls.create_lora_weights = _patched_create_lora_weights
    cls.weight = _patched_weight
    cls._quantized_lora_patched = True


def _patch_lora_utils(mod: Any) -> None:
    """Infer dtype from `lm_head.scales` or `lm_head.weight_scale` when `lm_head.weight` is absent."""
    import torch
    from vllm.lora.layers.utils import _get_lora_device

    orig_fn = getattr(mod, "from_layer_logits_processor", None)
    if orig_fn is None or getattr(orig_fn, "_quantized_lora_patched", False):
        return

    @functools.wraps(orig_fn)
    def _patched_from_layer_logits_processor(
        layer, lm_head, max_loras, lora_config, model_config=None
    ):
        if hasattr(lm_head, "weight"):
            return orig_fn(layer, lm_head, max_loras, lora_config, model_config)
        dev = _get_lora_device(lm_head)
        if hasattr(lm_head, "scales"):
            dt = lm_head.scales.dtype
        elif hasattr(lm_head, "weight_scale"):
            dt = lm_head.weight_scale.dtype
        else:
            dt = (
                lora_config.lora_dtype
                if lora_config.lora_dtype != "auto"
                else torch.bfloat16
            )
        ret = mod.LogitsProcessorWithLoRA(
            layer,
            lm_head.embedding_dim,
            dt,
            dev,
            lm_head.get_sharded_to_full_mapping(),
        )
        ret.create_lora_weights(max_loras, lora_config, model_config)
        return ret

    _patched_from_layer_logits_processor._quantized_lora_patched = True
    mod.from_layer_logits_processor = _patched_from_layer_logits_processor

    mm_mod = sys.modules.get("vllm.lora.model_manager")
    if mm_mod is not None and hasattr(mm_mod, "from_layer_logits_processor"):
        mm_mod.from_layer_logits_processor = _patched_from_layer_logits_processor


_TARGET_HOOKS = {
    "vllm.lora.layers.vocab_parallel_embedding": _patch_vocab_embedding,
    "vllm.lora.utils": _patch_lora_utils,
}


class _QuantizedLoraLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: importlib.abc.Loader, hook_fn: Any) -> None:
        self._orig = orig_loader
        self._hook = hook_fn

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        self._hook(module)


class _QuantizedLoraFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._busy: set[str] = set()

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        hook = _TARGET_HOOKS.get(fullname)
        if hook is None or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _QuantizedLoraLoader(spec.loader, hook)
            return spec
        finally:
            self._busy.discard(fullname)


def apply_quantized_lora_patch() -> None:
    """Install lazy MetaPathFinder hooks and patch any already-imported LoRA modules."""
    for mod_name, hook_fn in _TARGET_HOOKS.items():
        loaded = sys.modules.get(mod_name)
        if loaded is not None:
            hook_fn(loaded)

    if not any(type(f).__name__ == "_QuantizedLoraFinder" for f in sys.meta_path):
        sys.meta_path.insert(0, _QuantizedLoraFinder())
