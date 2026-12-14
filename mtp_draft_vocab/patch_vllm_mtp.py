# SPDX-License-Identifier: Apache-2.0
"""
Runtime Monkey Patch for vLLM (v0.35.0+): Qwen 4 Vocab-Truncated MTP Draft Head.

Attribution:
    Adapted from `syv-ai/HyperQwen` (`patches/qwen3_5-mtp-draft-vocab.patch`,
    by Morten Henrichsen `@mhenrichsen` and contributors, Apache-2.0) into an
    in-memory runtime monkey patch targeting `vllm.models.qwen4_exp.nvidia.mtp`
    (`Qwen4ExpMultiTokenPredictor` & `Qwen4ExpMTP`).

Environment Variables:
    MTP_DRAFT_VOCAB: `"1"` (default) activates `draft_lm_head` when
        `mtp_draft_vocab_ids.pt` is present in the model directory. `"0"` disables
        the truncated draft head and skips `mtp.draft_lm_head.*` checkpoint weights.

Summary of Runtime Hooks:
    1. `Qwen4ExpMultiTokenPredictor.__init__`: Loads `mtp_draft_vocab_ids.pt` and binds
       the truncated `self.draft_lm_head` (`ParallelLMHead`), detecting unquantized BF16
       `draft_lm_head` via `extra_config` or `model.safetensors.index.json`.
    2. `Qwen4ExpMultiTokenPredictor.process_weights_after_loading`: Moves `draft_vocab_ids`
       onto the CUDA device before piecewise CUDA graph capture.
    3. `Qwen4ExpMTP.__init__`: Initializes `self.draft_logits_processor` sized to the
       truncated draft vocabulary.
    4. `Qwen4ExpMTP.compute_logits`: Projects hidden states through `draft_lm_head` and
       scatters logits into a `-inf`-initialized full-vocabulary tensor via `index_copy_`.
    5. `Qwen4ExpMTP.load_weights`: Safely filters out `draft_lm_head` checkpoint tensors
       when `MTP_DRAFT_VOCAB=0` (or when `mtp_draft_vocab_ids.pt` is absent).
    6. Legacy CUDA < 12.8 FlashInfer Ninja guard (automatic no-op on CUDA 12.8+/13.0).
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Iterable
from pathlib import Path
import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.qwen4_exp.nvidia import mtp as qwen4_mtp

# Use "vllm.*" logger name so vLLM's console handler prints it
logger = init_logger("vllm.mtp_draft_vocab")

_PATCHED = False


def _resolve_draft_quant_config(vllm_config: VllmConfig, model_dir: str, prefix: str):
    """Return `None` when `draft_lm_head` is stored unquantized (BF16), else `vllm_config.quant_config`."""
    draft_quant_config = vllm_config.quant_config
    if draft_quant_config is None:
        return None

    # 1. Explicit extra_config override (AutoRound / INC)
    ec = getattr(draft_quant_config, "extra_config", None)
    if ec:
        candidate_keys = (
            f"{prefix}.draft_lm_head" if prefix else "draft_lm_head",
            "mtp.draft_lm_head",
            "model.mtp.draft_lm_head",
            "model.language_model.mtp.draft_lm_head",
            "draft_lm_head",
        )
        for key in candidate_keys:
            entry = ec.get(key)
            if isinstance(entry, dict) and entry.get("bits", 16) >= 16:
                return None

    # 2. Checkpoint index fallback: if stored as plain .weight (no .qweight / .weight_packed), stay BF16
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f).get("weight_map", {})
            has_weight = any(k.endswith("draft_lm_head.weight") for k in wmap)
            has_quant = any(
                k.endswith(("draft_lm_head.qweight", "draft_lm_head.weight_packed"))
                for k in wmap
            )
            if has_weight and not has_quant:
                return None
        except Exception:
            pass

    return draft_quant_config


def apply_mtp_draft_patch() -> None:
    """Idempotently install Qwen 4 truncated MTP draft-vocab hooks."""
    global _PATCHED
    if _PATCHED:
        return

    PredictorCls = qwen4_mtp.Qwen4ExpMultiTokenPredictor
    MTPCls = qwen4_mtp.Qwen4ExpMTP

    # 1. Hook Qwen4ExpMultiTokenPredictor.__init__ -> attach draft_vocab_ids & draft_lm_head
    orig_pred_init = PredictorCls.__init__

    @functools.wraps(orig_pred_init)
    def _patched_pred_init(self, *, vllm_config: VllmConfig, prefix: str = ""):
        orig_pred_init(self, vllm_config=vllm_config, prefix=prefix)

        self.draft_lm_head = None
        self.draft_vocab_ids = None

        model_dir = vllm_config.model_config.model
        ids_path = os.path.join(model_dir, "mtp_draft_vocab_ids.pt")

        if os.environ.get("MTP_DRAFT_VOCAB", "1") != "0" and os.path.isfile(ids_path):
            self.draft_vocab_ids = torch.load(
                ids_path, map_location="cpu", weights_only=True
            ).to(torch.int64)
            draft_vocab_size = int(self.draft_vocab_ids.numel())

            draft_quant_config = _resolve_draft_quant_config(
                vllm_config, model_dir, prefix
            )
            head_prefix = f"{prefix}.draft_lm_head" if prefix else "draft_lm_head"

            self.draft_lm_head = ParallelLMHead(
                draft_vocab_size,
                self.config.hidden_size,
                quant_config=draft_quant_config,
                prefix=head_prefix,
            )
            logger.info(
                "[MTP DraftVocab] Activated truncated Qwen4Exp draft_lm_head "
                "(%d tokens, quant=%s) from %s",
                draft_vocab_size,
                "unquantized" if draft_quant_config is None else type(draft_quant_config).__name__,
                ids_path,
            )

    PredictorCls.__init__ = _patched_pred_init

    # 2. Hook Qwen4ExpMultiTokenPredictor.process_weights_after_loading -> move IDs to CUDA
    orig_process_weights = PredictorCls.process_weights_after_loading

    @functools.wraps(orig_process_weights)
    def _patched_process_weights(self) -> None:
        orig_process_weights(self)
        ids = getattr(self, "draft_vocab_ids", None)
        if ids is not None and not ids.is_cuda:
            head = getattr(self, "draft_lm_head", None)
            device = None
            if head is not None:
                device = next((p.device for p in head.parameters() if p.is_cuda), None)
            if device is None:
                device = next((p.device for p in self.parameters() if p.is_cuda), None)
            if device is not None:
                self.draft_vocab_ids = ids.to(device=device, non_blocking=False)

    PredictorCls.process_weights_after_loading = _patched_process_weights

    # 3. Hook Qwen4ExpMTP.__init__ -> attach draft_logits_processor sized to draft_vocab_ids
    orig_mtp_init = MTPCls.__init__

    @functools.wraps(orig_mtp_init)
    def _patched_mtp_init(self, *, vllm_config: VllmConfig, prefix: str = ""):
        orig_mtp_init(self, vllm_config=vllm_config, prefix=prefix)
        self.draft_logits_processor = (
            LogitsProcessor(int(self.model.draft_vocab_ids.numel()))
            if getattr(self.model, "draft_lm_head", None) is not None
            else None
        )

    MTPCls.__init__ = _patched_mtp_init

    # 4. Hook Qwen4ExpMTP.compute_logits -> project draft_lm_head & scatter into full vocab
    orig_compute_logits = MTPCls.compute_logits

    @functools.wraps(orig_compute_logits)
    def _patched_compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        if getattr(self, "draft_logits_processor", None) is not None:
            sub = self.draft_logits_processor(self.model.draft_lm_head, hidden_states)
            if sub is None:
                return None
            ids = self.model.draft_vocab_ids
            if ids.device != sub.device:
                ids = ids.to(sub.device)
                self.model.draft_vocab_ids = ids
            full = sub.new_full((sub.shape[0], self.config.vocab_size), float("-inf"))
            full.index_copy_(1, ids, sub)
            return full
        return orig_compute_logits(self, hidden_states, spec_step_idx)

    MTPCls.compute_logits = _patched_compute_logits

    # 5. Hook Qwen4ExpMTP.load_weights -> skip mtp.draft_lm_head.* when disabled
    orig_load_weights = MTPCls.load_weights

    @functools.wraps(orig_load_weights)
    def _patched_load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        if getattr(self.model, "draft_lm_head", None) is None:
            def _skip_draft_head():
                for name, weight in weights:
                    if "draft_lm_head" in name:
                        continue
                    yield name, weight
            return orig_load_weights(self, _skip_draft_head())
        return orig_load_weights(self, weights)

    MTPCls.load_weights = _patched_load_weights

    # 6. Legacy CUDA < 12.8 FlashInfer JIT guard (no-op on CUDA 12.8+ / 13.0)
    try:
        cuda_ver = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
        if cuda_ver < (12, 8):
            import flashinfer.jit.core as _fi_core
            import flashinfer.jit.cpp_ext as _fi_cpp_ext

            _orig_run_ninja = _fi_cpp_ext.run_ninja
            if not getattr(_fi_cpp_ext, "_nvcc_12_4_patched", False):
                @functools.wraps(_orig_run_ninja)
                def _patched_run_ninja(workdir, ninja_file, verbose=False):
                    p = Path(ninja_file)
                    if p.is_file():
                        content = p.read_text()
                        if "--compress-mode=size" in content:
                            p.write_text(content.replace("--compress-mode=size", ""))
                    return _orig_run_ninja(workdir, ninja_file, verbose)

                _fi_cpp_ext.run_ninja = _patched_run_ninja
                _fi_core.run_ninja = _patched_run_ninja
                _fi_cpp_ext._nvcc_12_4_patched = True
    except Exception:
        pass

    _PATCHED = True


# Apply immediately upon import
apply_mtp_draft_patch()
