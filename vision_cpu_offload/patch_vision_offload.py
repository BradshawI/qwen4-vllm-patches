# SPDX-License-Identifier: Apache-2.0
"""
Runtime Monkey Patch for vLLM (v0.33.0 - v0.35.0+): Qwen 3 / Qwen 4 Vision Tower
CPU Offload (Bulk-Copy Mode).

Attribution:
    Adapted from `syv-ai/HyperQwen` (`patches/vision-tower-cpu-offload.patch`,
    commit `ee0837e9ad`, by Morten Henrichsen `@mhenrichsen` and contributors,
    Apache-2.0) into an in-memory runtime monkey patch.

Target:
    `vllm.model_executor.models.qwen3_vl.Qwen3_VisionTransformer`, which
    `Qwen4ExpForConditionalGeneration` reuses for its 27-block BF16 vision tower
    (~0.41 GiB/rank on Qwen4-35B-A3B).

Environment Variables:
    VISION_OFFLOAD: Set `"0"` to disable vision offloading without removing the patch
        (defaults to `"1"`).
    VLLM_VISION_CPU_OFFLOAD_GB: Dedicated pinned host RAM budget in GiB for vision
        modules (`merger`, `deepstack_merger_list`, `blocks`). Uses `UVAOffloader`
        with `uva_offloading = False` (bulk-copy per forward pass instead of PCIe
        zero-copy GEMM reads). Defaults to `"0"` (disabled unless > 0).
"""

from __future__ import annotations

import functools
import os
import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.models import qwen3_vl

# Use "vllm.*" logger name so vLLM's console handler prints it
logger = init_logger("vllm.vision_offload")

_PATCHED = False


def apply_vision_offload_patch() -> None:
    """Idempotently register `VLLM_VISION_CPU_OFFLOAD_GB` and wrap `Qwen3_VisionTransformer.__init__`."""
    global _PATCHED
    if _PATCHED:
        return

    # 1. Register env var in vllm.envs to prevent "Unknown vLLM environment variable" warnings
    if hasattr(envs, "environment_variables"):
        envs.environment_variables["VLLM_VISION_CPU_OFFLOAD_GB"] = lambda: float(
            os.getenv("VLLM_VISION_CPU_OFFLOAD_GB", "0")
        )

    # 2. Wrap Qwen3_VisionTransformer.__init__
    VisionCls = qwen3_vl.Qwen3_VisionTransformer
    orig_vision_init = VisionCls.__init__

    @functools.wraps(orig_vision_init)
    def _patched_vision_init(self, *args, **kwargs):
        orig_vision_init(self, *args, **kwargs)

        if os.getenv("VISION_OFFLOAD", "1") == "0":
            return

        offload_gb = float(os.getenv("VLLM_VISION_CPU_OFFLOAD_GB", "0"))
        if offload_gb > 0:
            from vllm.model_executor.offloader.uva import UVAOffloader

            vision_offloader = UVAOffloader(int(offload_gb * 1024**3))
            # Bulk-copy each module for its forward pass (faster than UVA zero-copy over PCIe)
            vision_offloader.uva_offloading = False

            if getattr(self, "merger", None) is not None:
                list(vision_offloader.wrap_modules(iter([self.merger])))

            if getattr(self, "deepstack_merger_list", None) is not None:
                self.deepstack_merger_list = nn.ModuleList(
                    vision_offloader.wrap_modules(iter(self.deepstack_merger_list))
                )

            if getattr(self, "blocks", None) is not None:
                self.blocks = nn.ModuleList(
                    vision_offloader.wrap_modules(iter(self.blocks))
                )

            self._vision_offloader = vision_offloader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            offloaded_gib = vision_offloader.cpu_offload_bytes / (1024**3)
            logger.info(
                "[Vision Offload] Offloaded %s (merger + %d deepstack + %d blocks = %.2f GiB/rank) "
                "to pinned host RAM via UVAOffloader (budget=%.2f GiB, bulk-copy mode)",
                type(self).__name__,
                len(self.deepstack_merger_list) if hasattr(self, "deepstack_merger_list") else 0,
                len(self.blocks) if hasattr(self, "blocks") else 0,
                offloaded_gib,
                offload_gb,
            )

    VisionCls.__init__ = _patched_vision_init
    _PATCHED = True


# Apply immediately upon import
apply_vision_offload_patch()
