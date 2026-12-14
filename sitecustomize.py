# SPDX-License-Identifier: Apache-2.0
"""
Python Startup Hook (`sitecustomize.py`) for vLLM Runtime Monkey Patches (Qwen 4).

How This Works:
    When `vLLM_Patches/qwen4/` is on `PYTHONPATH` and vLLM spawns tensor-parallel
    workers (`VLLM_WORKER_MULTIPROC_METHOD=spawn`), Python automatically imports
    `sitecustomize` on startup in both the API server process and every TP worker.

    It discovers sibling patch directories under `vLLM_Patches/qwen4/` (appending
    them to `sys.path` as fallbacks so model-local overrides on `PYTHONPATH` take
    precedence) and applies enabled patches in dependency order:
        1. `quantized_embedding`     (must run before model construction)
        2. `mtp_draft_vocab`         (wraps Qwen4ExpMTP.compute_logits for draft scatter)
        3. `vision_cpu_offload`      (wraps Qwen3_VisionTransformer.__init__)
        4. `quantized_lora_compat`   (installs lazy MetaPathFinder for vllm.lora.*)
        5. `english_only_filter`     (MUST run after #2 so it masks logits AFTER
                                      MTP draft_vocab scatter into full 248k logits)

Controls:
    `VLLM_PATCH_LIST`: Optional space-delimited subset of patch folder names.
        When unset, all five patches are enabled.
"""

import os
import sys

if "vllm_env" in sys.prefix:
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    _ALL_PATCHES = (
        "quantized_embedding",
        "mtp_draft_vocab",
        "vision_cpu_offload",
        "quantized_lora_compat",
        "english_only_filter",
    )

    _env_list = os.environ.get("VLLM_PATCH_LIST")
    _enabled = set(_env_list.split()) if _env_list is not None else set(_ALL_PATCHES)

    for _sub in _ALL_PATCHES:
        if _sub not in _enabled:
            continue
        _p = os.path.join(_BASE_DIR, _sub)
        if os.path.isdir(_p) and _p not in sys.path:
            # Append as fallback so model-local ${MODEL_PATH}/<patch> dirs on PYTHONPATH win
            sys.path.append(_p)

    # 1. Quantized Embedding Monkey Patch (Humming compressed-tensors + INC/Marlin Triton gather)
    if "quantized_embedding" in _enabled:
        try:
            import patch_quantized_embedding
            patch_quantized_embedding.apply_quantized_embedding_patch()
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] Warning: Failed to apply quantized_embedding patch: {e}\n")

    # 2. MTP Draft Vocab Monkey Patch
    if "mtp_draft_vocab" in _enabled:
        try:
            import patch_vllm_mtp
            patch_vllm_mtp.apply_mtp_draft_patch()
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] Warning: Failed to apply mtp_draft_vocab patch: {e}\n")

    # 3. Vision Tower CPU Offload Monkey Patch
    if "vision_cpu_offload" in _enabled:
        try:
            import patch_vision_offload
            patch_vision_offload.apply_vision_offload_patch()
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] Warning: Failed to apply vision_cpu_offload patch: {e}\n")

    # 4. Quantized Head LoRA Compatibility Monkey Patch (lazy MetaPathFinder; 0 overhead if unused)
    if "quantized_lora_compat" in _enabled:
        try:
            import patch_quantized_lora
            patch_quantized_lora.apply_quantized_lora_patch()
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] Warning: Failed to apply quantized_lora_compat patch: {e}\n")

    # 5. English / Math-Only Token Filter (must run AFTER patch_vllm_mtp; gated on ENGLISH_ONLY_OUTPUT=1)
    if "english_only_filter" in _enabled:
        try:
            import patch_english_only
            patch_english_only.apply_english_only_patch()
        except Exception as e:
            sys.stderr.write(f"[sitecustomize] Warning: Failed to apply english_only_filter patch: {e}\n")
