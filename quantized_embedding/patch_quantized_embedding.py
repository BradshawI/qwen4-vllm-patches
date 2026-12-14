# SPDX-License-Identifier: Apache-2.0
"""
Runtime Monkey Patch for vLLM (v0.33.0 - v0.35.0+): Quantized `VocabParallelEmbedding`
Support for Humming (`compressed-tensors`) and Marlin (`inc` / AutoRound).

Summary of Runtime Hooks:
    1. `INCLinearMethod.process_weights_after_loading` (INC/Marlin only):
       Skips Marlin 2D GEMM weight repacking when the layer is `VocabParallelEmbedding`.
    2. `INCLinearMethod.embedding` (INC/Marlin only):
       Binds `_w8_g128_embedding_gather_kernel` (fused Triton W8_G128 dequantize-on-gather).
    3. `INCConfig.get_quant_method` (INC/Marlin only):
       Allows `VocabParallelEmbedding` (excluding `ParallelLMHead`) to resolve a
       quantized scheme when `embed_tokens` is configured in `extra_config`.
    4. `VocabParallelEmbedding.__init__` (REQUIRED for BOTH Humming & Marlin):
       Upstream `vllm.models.qwen4_exp.nvidia.{model,mtp}` instantiates
       `VocabParallelEmbedding(vocab_size, hidden_size)` without passing
       `quant_config` or `prefix`. Hook #4 injects `vllm_config.quant_config` and
       `prefix="embed_tokens"` when omitted, enabling native
       `CompressedTensorsEmbeddingWNA16Int` (Humming) and `INCLinearMethod` (Marlin).
"""

from __future__ import annotations

import functools
import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.quantization.inc.inc import INCConfig
from vllm.model_executor.layers.quantization.inc.inc_linear import INCLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

_PATCHED = False


# ---------------------------------------------------------------------------
# Fused Triton Kernel: Dequantize-on-Gather (INC/AutoRound W8_G128 -> BF16/FP16)
# ---------------------------------------------------------------------------
@triton.jit
def _w8_g128_embedding_gather_kernel(
    input_ids_ptr,              # [N] Long tensor of token IDs
    qweight_ptr,                # [K_packed, V] Int32 tensor (K_packed = hidden_dim // 4)
    scales_ptr,                 # [Num_groups, V] BF16/FP16 tensor (Num_groups = hidden_dim // 128)
    output_ptr,                 # [N, hidden_dim] Output activations
    N,                          # Total number of tokens in the batch
    hidden_dim: tl.constexpr,   # Model hidden dimension (e.g., 2048 for Qwen 4)
    stride_qw_k: tl.constexpr,  # Stride across K_packed dimension in qweight
    stride_qw_v: tl.constexpr,  # Stride across Vocab dimension in qweight
    stride_sc_g: tl.constexpr,  # Stride across Group dimension in scales
    stride_sc_v: tl.constexpr,  # Stride across Vocab dimension in scales
    stride_out_n: tl.constexpr, # Stride across Token dimension in output
    stride_out_h: tl.constexpr, # Stride across Hidden dimension in output
    BLOCK_SIZE: tl.constexpr,   # Hidden features processed per program block
):
    pid_n = tl.program_id(axis=0)
    pid_block = tl.program_id(axis=1)

    if pid_n >= N:
        return

    token_id = tl.load(input_ids_ptr + pid_n)
    col_offsets = pid_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < hidden_dim
    out_offset = pid_n * stride_out_n + col_offsets * stride_out_h
    out_dtype = output_ptr.dtype.element_ty

    # Masked/out-of-shard TP tokens (< 0) produce zeros (reduced across TP ranks later)
    if token_id < 0:
        tl.store(output_ptr + out_offset, tl.zeros([BLOCK_SIZE], dtype=out_dtype), mask=mask)
        return

    packed_rows = col_offsets // 4
    sub_bytes = col_offsets % 4

    qw_offsets = packed_rows * stride_qw_k + token_id * stride_qw_v
    packed_val = tl.load(qweight_ptr + qw_offsets, mask=mask, other=0)

    # Unpack symmetric uint8 (zero-point = 128) into signed float32
    shift_amt = sub_bytes * 8
    u8 = (packed_val >> shift_amt) & 0xFF
    val = u8.to(tl.float32) - 128.0

    group_idx = col_offsets // 128
    sc_offsets = group_idx * stride_sc_g + token_id * stride_sc_v
    scale = tl.load(scales_ptr + sc_offsets, mask=mask, other=0.0).to(tl.float32)

    out_val = (val * scale).to(out_dtype)
    tl.store(output_ptr + out_offset, out_val, mask=mask)


def fused_w8_g128_embedding(layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
    """Dispatch the fused Triton dequantize-on-gather kernel for `VocabParallelEmbedding`."""
    flat_ids = input_.reshape(-1).long()
    n_tokens = flat_ids.numel()
    hidden_dim = layer.qweight.shape[0] * 4  # 4 INT8 values packed per INT32

    out = torch.empty(
        (n_tokens, hidden_dim),
        device=layer.qweight.device,
        dtype=layer.scales.dtype,
    )

    BLOCK_SIZE = 512
    grid = (n_tokens, triton.cdiv(hidden_dim, BLOCK_SIZE))

    _w8_g128_embedding_gather_kernel[grid](
        flat_ids,
        layer.qweight,
        layer.scales,
        out,
        n_tokens,
        hidden_dim=hidden_dim,
        stride_qw_k=layer.qweight.stride(0),
        stride_qw_v=layer.qweight.stride(1),
        stride_sc_g=layer.scales.stride(0),
        stride_sc_v=layer.scales.stride(1),
        stride_out_n=out.stride(0),
        stride_out_h=out.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )

    return out.reshape(*input_.shape, hidden_dim)


def apply_quantized_embedding_patch() -> None:
    """Idempotently install all four quantized-embedding hooks."""
    global _PATCHED
    if _PATCHED:
        return

    # 1. Guard process_weights_after_loading against Marlin GEMM repacking on embeddings
    orig_process = getattr(INCLinearMethod, "process_weights_after_loading", None)
    if orig_process and not getattr(INCLinearMethod, "_runtime_guarded", False):
        @functools.wraps(orig_process)
        def _safe_process_weights(self, layer: torch.nn.Module):
            if layer.__class__.__name__ == "VocabParallelEmbedding":
                return
            return orig_process(self, layer)

        INCLinearMethod.process_weights_after_loading = _safe_process_weights
        INCLinearMethod._runtime_guarded = True

    # 2. Bind fused Triton gather kernel as INCLinearMethod.embedding
    def _inc_embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return fused_w8_g128_embedding(layer, input_)

    INCLinearMethod.embedding = _inc_embedding

    # 3. Allow INCConfig.get_quant_method to quantize VocabParallelEmbedding from extra_config
    orig_get_quant_method = INCConfig.get_quant_method
    if not getattr(INCConfig, "_embed_patched", False):
        @functools.wraps(orig_get_quant_method)
        def _patched_get_quant_method(self, layer: torch.nn.Module, prefix: str):
            if isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead):
                target_prefix = prefix or "embed_tokens"
                if self.extra_config:
                    matched = False
                    for k, v in self.extra_config.items():
                        if (
                            k == target_prefix
                            or k.endswith(f".{target_prefix}")
                            or target_prefix.endswith(f".{k}")
                        ) and isinstance(v, dict):
                            if v.get("bits", 16) < 16:
                                matched = True
                                break
                    if matched:
                        from vllm.model_executor.layers.quantization.inc.schemes.factory import (
                            resolve_scheme,
                        )
                        layer_config = self.config_parser.resolve(layer, target_prefix)
                        if layer_config.quantized:
                            scheme = resolve_scheme(layer_config)
                            return scheme.get_linear_method(self, layer, target_prefix, layer_config)
                return None
            return orig_get_quant_method(self, layer, prefix)

        INCConfig.get_quant_method = _patched_get_quant_method
        INCConfig._embed_patched = True

    # 4. Auto-inject quant_config + prefix into VocabParallelEmbedding when omitted by model __init__
    #    Required for BOTH compressed-tensors (Humming) and INC (Marlin) on Qwen4ExpModel & Qwen4ExpMTP.
    orig_vpe_init = VocabParallelEmbedding.__init__
    if not getattr(VocabParallelEmbedding, "_vpe_quant_patched", False):
        @functools.wraps(orig_vpe_init)
        def _patched_vpe_init(self, *args, **kwargs):
            if (
                not isinstance(self, ParallelLMHead)
                and len(args) < 6
                and kwargs.get("quant_config") is None
            ):
                try:
                    from vllm.config import get_current_vllm_config
                    vllm_cfg = get_current_vllm_config()
                    if vllm_cfg is not None and getattr(vllm_cfg, "quant_config", None) is not None:
                        kwargs["quant_config"] = vllm_cfg.quant_config
                        if len(args) < 7 and not kwargs.get("prefix"):
                            kwargs["prefix"] = "embed_tokens"
                except Exception:
                    pass
            return orig_vpe_init(self, *args, **kwargs)

        VocabParallelEmbedding.__init__ = _patched_vpe_init
        VocabParallelEmbedding._vpe_quant_patched = True

    _PATCHED = True


# Backwards-compatible alias
apply_inc_embedding_patch = apply_quantized_embedding_patch

# Apply immediately upon import
apply_quantized_embedding_patch()
