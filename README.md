# qwen4-vllm-patches

**In-memory vLLM runtime monkey patches for quantized `Qwen/Qwen4-35B-A3B` (`Humming` & `Marlin`) — zero edits to `site-packages`.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![vLLM](https://img.shields.io/badge/vLLM-0.35.0%2B-informational)](#compatibility)
[![Backends](https://img.shields.io/badge/Backends-Humming_%7C_Marlin-success)](#patch-overview)

All patches load automatically at Python interpreter startup via `sitecustomize.py` and `PYTHONPATH` across both the API server and spawned tensor-parallel workers (`VLLM_WORKER_MULTIPROC_METHOD=spawn`), keeping your virtual environment clean across vLLM upgrades.

---

## Why This Exists

Serving heavily quantized `Qwen/Qwen4-35B-A3B` checkpoints on consumer dual-GPU setups (e.g., 2× 24 GB RTX 3090 / 3090 Ti, `sm_86`, TP=2) hits five gaps in upstream `vLLM 0.35.0rc1`:

1. **`embed_tokens` quantization is silently dropped** — `vllm.models.qwen4_exp.nvidia.{model,mtp}` instantiates `VocabParallelEmbedding` without `quant_config` or `prefix`, and INC/Marlin lacks an embedding gather kernel.
2. **Full-vocab MTP drafting wastes bandwidth** — Stock `Qwen4ExpMTP` projects all `248,320` vocab rows per draft step and rejects truncated `mtp.draft_lm_head` checkpoints.
3. **Idle BF16 vision weights eat ~0.41 GiB VRAM/rank** — `Qwen4ExpForConditionalGeneration` loads the 27-block `Qwen3_VisionTransformer` onto GPU even for text-heavy / long-context workloads.
4. **LoRA init crashes on quantized heads** — `VocabParallelEmbeddingWithLoRA` and `from_layer_logits_processor` assume `.weight` exists rather than `.qweight` or `.weight_packed`.
5. **Multilingual vocab bleed** — Reasoning (`<think>`) or output streams can occasionally emit unwanted non-Latin tokens from the 248k vocabulary.

Each patch resolves one issue **in memory** with zero permanent modifications to `site-packages`.

---

## Repository Structure

```text
qwen4-vllm-patches/
├── LICENSE
├── README.md
├── sitecustomize.py                              # Startup orchestrator (chains all 5 modules in order)
├── quantized_embedding/
│   └── patch_quantized_embedding.py              # W8_G128 VocabParallelEmbedding (Humming + Marlin Triton)
├── mtp_draft_vocab/
│   └── patch_vllm_mtp.py                         # Pruned-vocab MTP draft head (mtp.draft_lm_head)
├── vision_cpu_offload/
│   └── patch_vision_offload.py                   # Dedicated pinned-RAM offload for Qwen3_VisionTransformer
├── quantized_lora_compat/
│   └── patch_quantized_lora.py                   # Lazy --enable-lora support for quantized heads
└── english_only_filter/
    └── patch_english_only.py                     # Optional -inf foreign-script logit mask
```

---

## Patch Overview & Load Order

`sitecustomize.py` loads all five modules in strict dependency order:

```text
PYTHONPATH (worker spawn)
  └─► sitecustomize.py
        ├── 1. quantized_embedding      (wraps VocabParallelEmbedding.__init__ + INC Triton gather)
        ├── 2. mtp_draft_vocab          (wraps Qwen4ExpMTP.compute_logits for draft_lm_head scatter)
        ├── 3. vision_cpu_offload       (wraps Qwen3_VisionTransformer.__init__ via UVAOffloader)
        ├── 4. quantized_lora_compat    (installs lazy MetaPathFinder for vllm.lora.*)
        └── 5. english_only_filter      (MUST run after #2; masks full 248k logits post-scatter)
```

| # | Module | Target Classes | Backends | Key Controls |
|---|---|---|---|---|
| 1 | [`quantized_embedding`](quantized_embedding/patch_quantized_embedding.py) | `VocabParallelEmbedding`, `INCConfig`, `INCLinearMethod` | Humming & Marlin | Auto-enabled when `quant_config` exists |
| 2 | [`mtp_draft_vocab`](mtp_draft_vocab/patch_vllm_mtp.py) | `Qwen4ExpMultiTokenPredictor`, `Qwen4ExpMTP` | Humming & Marlin | `MTP_DRAFT_VOCAB=1\|0` |
| 3 | [`vision_cpu_offload`](vision_cpu_offload/patch_vision_offload.py) | `qwen3_vl.Qwen3_VisionTransformer` | Humming & Marlin | `VISION_OFFLOAD=1\|0`, `VLLM_VISION_CPU_OFFLOAD_GB` |
| 4 | [`quantized_lora_compat`](quantized_lora_compat/patch_quantized_lora.py) | `VocabParallelEmbeddingWithLoRA`, `vllm.lora.utils` | Marlin *(see note)* | Lazy; zero overhead when `--enable-lora` is off |
| 5 | [`english_only_filter`](english_only_filter/patch_english_only.py) | `Qwen4ExpForCausalLM`, `Qwen4ExpMTP` | Humming & Marlin | `ENGLISH_ONLY_OUTPUT=0\|1` (default `0`) |

---

## Quick Start

### 1. Clone

```bash
git clone git@github.com:BradshawI/qwen4-vllm-patches.git /home/ian/vLLM_Patches/qwen4
```

### 2. Launch vLLM with `PYTHONPATH` + `spawn`

`VLLM_WORKER_MULTIPROC_METHOD=spawn` ensures every TP worker rank inherits `PYTHONPATH` and executes `sitecustomize.py` before model construction:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="/home/ian/vLLM_Patches/qwen4:${PYTHONPATH:-}"

# Runtime patch toggles
export MTP_DRAFT_VOCAB=1
export VISION_OFFLOAD=1
export VLLM_VISION_CPU_OFFLOAD_GB=2
export ENGLISH_ONLY_OUTPUT=1

vllm serve /path/to/qwen4-35b-a3b-humming-6.2-bpw \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --moe-backend humming \
  --engram-config '{"disk_offload":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4
```

> **Note on Virtual Environment Guard:** `sitecustomize.py` checks `if "vllm_env" in sys.prefix:` so unrelated system Python utilities that happen to inherit `PYTHONPATH` are left untouched. If your virtual environment uses a different directory name (e.g., `.venv` or `conda`), update that check on line 28 of [`sitecustomize.py`](sitecustomize.py).

> **Note on Model-Local Overrides:** If you put the root repo at the **end** of `PYTHONPATH` (after any `${MODEL_PATH}/<patch_name>` directories), `sitecustomize.py` uses `sys.path.append` so model-local patch overrides take precedence without being shadowed.

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `MTP_DRAFT_VOCAB` | `1` | `1` loads `mtp_draft_vocab_ids.pt` + `mtp.draft_lm_head` when present; `0` skips `draft_lm_head` weights cleanly. |
| `VISION_OFFLOAD` | `1` | Master toggle for vision tower CPU offloading (`0` disables without removing the patch). |
| `VLLM_VISION_CPU_OFFLOAD_GB` | `0` | Pinned host RAM budget in GiB for `Qwen3_VisionTransformer` (recommended: `2`). Registered in `vllm.envs` to avoid unknown-var warnings. |
| `ENGLISH_ONLY_OUTPUT` | `0` | `1` masks `~105,081 / 248,320` foreign-script tokens to `-inf` in `compute_logits` (main model + MTP). Defaults to `0` so extraction/evals stay unfiltered. |

---

## Technical Deep Dive

<details>
<summary><strong>1. <code>quantized_embedding</code> — Humming &amp; Marlin W8_G128 Embeddings</strong></summary>

* **Upstream gap:** `vllm/models/qwen4_exp/nvidia/model.py` (`Qwen4ExpModel`) and `vllm/models/qwen4_exp/nvidia/mtp.py` (`Qwen4ExpMultiTokenPredictor`) construct `VocabParallelEmbedding(vocab_size, hidden_size)` without passing `quant_config` or `prefix`. For INC/Marlin checkpoints, `INCLinearMethod` also lacks `.embedding()` (triggering `NotImplementedError`) and runs 2D GEMM repacking in `process_weights_after_loading`.
* **Solution:**
  * **Hook #4 (Humming & Marlin):** Wraps `VocabParallelEmbedding.__init__` to inject `vllm_config.quant_config` and `prefix="embed_tokens"` when omitted, routing Humming (`compressed-tensors`) cleanly to `CompressedTensorsEmbeddingWNA16Int`.
  * **Hooks #1–#3 (Marlin / INC):** Guards `INCLinearMethod.process_weights_after_loading`, resolves `VocabParallelEmbedding` from `INCConfig.extra_config`, and binds a fused `@triton.jit` dequantize-on-gather kernel (`_w8_g128_embedding_gather_kernel`) that unpacks INT32-packed symmetric INT8 weights + `group_size=128` scales in registers.

</details>

<details>
<summary><strong>2. <code>mtp_draft_vocab</code> — Truncated-Vocab MTP Draft Head</strong></summary>

* **Motivation:** Pruning `mtp.draft_lm_head.weight` from `248,320` rows down to e.g. `49,152` canonical tokens (`mtp_draft_vocab_ids.pt`) cuts draft-step GEMM size and PCIe `all_gather` overhead by `~5×` while keeping target-model speculative verification mathematically exact.
* **Solution:**
  * Hooks `Qwen4ExpMultiTokenPredictor.__init__` to load `mtp_draft_vocab_ids.pt` and bind `self.draft_lm_head` (`ParallelLMHead`), automatically staying BF16 when `extra_config` or `model.safetensors.index.json` stores plain `.weight` (vs `.qweight` / `.weight_packed`).
  * Moves `draft_vocab_ids` onto CUDA in `process_weights_after_loading` before piecewise CUDA graph capture.
  * Computes `[N, K_draft]` logits in `Qwen4ExpMTP.compute_logits` and scatters them into a `-inf` `[N, 248320]` tensor via `index_copy_`.
  * Filters out `draft_lm_head` weights in `load_weights` when `MTP_DRAFT_VOCAB=0`.
  * Includes a legacy CUDA `< 12.8` FlashInfer `--compress-mode=size` Ninja guard (automatic no-op on CUDA 12.8+/13.0).

</details>

<details>
<summary><strong>3. <code>vision_cpu_offload</code> — Dedicated Vision Tower Offload</strong></summary>

* **Motivation:** `Qwen4ExpForConditionalGeneration` reuses `qwen3_vl.Qwen3_VisionTransformer` (`~0.41 GiB/rank` in BF16). Offloading only the vision tower preserves all 24 GB GPU headroom for the MoE backbone and KV cache without slowing language layers.
* **Solution:** Dynamically registers `VLLM_VISION_CPU_OFFLOAD_GB` in `vllm.envs` and wraps `merger`, `deepstack_merger_list`, and `blocks` with `UVAOffloader` in **bulk-copy mode** (`uva_offloading = False`, faster than PCIe UVA zero-copy reads).

</details>

<details>
<summary><strong>4. <code>quantized_lora_compat</code> — Lazy LoRA Support on Quantized Heads</strong></summary>

* **Motivation:** `VocabParallelEmbeddingWithLoRA` and `from_layer_logits_processor` fail when `.weight` is absent on quantized `embed_tokens` or `lm_head`.
* **Solution:** Installs a `sys.meta_path` loader (`_QuantizedLoraFinder`) for `vllm.lora.layers.vocab_parallel_embedding` and `vllm.lora.utils` supporting both `.qweight`/`.scales` (INC/Marlin) and `.weight_packed`/`.weight_scale` (`compressed-tensors`), with zero overhead when `--enable-lora` is off.
* *Upstream limitation:* In vLLM `0.35.0rc1`, `--enable-lora` is rejected when `--moe-backend=humming` is active, so this currently applies to Marlin / non-Humming MoE backends.

</details>

<details>
<summary><strong>5. <code>english_only_filter</code> — Static Foreign-Script Logit Mask</strong></summary>

* **Behavior:** Lazily builds and caches (in `/tmp/qwen4_english_only_mask_<sha1>.pt`) a static boolean mask over the `248,320` vocabulary, masking `~105,081` foreign-script tokens (CJK, Hangul, Kana, Cyrillic, Arabic, Indic, Thai, etc.) to `-inf` inside both `Qwen4ExpForCausalLM.compute_logits` and `Qwen4ExpMTP.compute_logits` before sampling.
* **Preserved tokens:** English, ASCII, Latin-1 / Latin Extended-A, Greek & Coptic (`0x0370..0x03FF`), Unicode math blocks (`0x2070..0x214F`, `0x1D400..0x1D7FF`), box-drawing, emojis, special tokens, and partial UTF-8 byte fragments (`\ufffd`).

</details>

---

## Verification

Run this read-only check (requires no GPUs) to verify `sitecustomize.py` and all five hooks initialize cleanly:

```bash
PYTHONDONTWRITEBYTECODE=1 ENGLISH_ONLY_OUTPUT=1 \
  PYTHONPATH="/home/ian/vLLM_Patches/qwen4" \
  /home/ian/vllm_env/bin/python - <<'EOF'
import sys
import sitecustomize
import patch_quantized_embedding
import patch_vllm_mtp
import patch_vision_offload
import patch_quantized_lora
import patch_english_only
import vllm.envs as envs
from vllm.model_executor.layers.quantization.base_config import method_has_implemented_embedding
from vllm.model_executor.layers.quantization.inc.inc_linear import INCLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.models.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpMTP

assert patch_quantized_embedding._PATCHED is True
assert patch_vllm_mtp._PATCHED is True
assert patch_vision_offload._PATCHED is True
assert patch_english_only._PATCHED is True
assert any(type(f).__name__ == "_QuantizedLoraFinder" for f in sys.meta_path)
assert method_has_implemented_embedding(INCLinearMethod)
assert getattr(VocabParallelEmbedding, "_vpe_quant_patched", False)
assert getattr(Qwen4ExpForCausalLM, "_english_only_patched", False)
assert getattr(Qwen4ExpMTP, "_english_only_patched", False)
assert "VLLM_VISION_CPU_OFFLOAD_GB" in envs.environment_variables
print("[OK] All 5 Qwen 4 vLLM runtime patches verified.")
EOF
```

---

## Compatibility & Tested Hardware

* **vLLM:** `0.35.0rc1+` (`vllm.models.qwen4_exp` — `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM`, `Qwen4ExpMTP`)
* **Model:** `Qwen/Qwen4-35B-A3B` (`compressed-tensors` W8/W6/W4 Humming & `auto_round` Marlin W8/W4)
* **Tested Hardware:** 2× NVIDIA RTX 3090 / 3090 Ti (`sm_86`, TP=2, 425k context, FP8 KV cache, disk-offloaded 38.15 GiB PLE)
  * Verified on `humming-6.2-bpw` (`fortress-4w8-eq`, `xhigh`, `seed=0`): **89.39%** GPQA-Diamond, **81.71%** LiveCodeBench v6, **100.00%** AIME 2026 (`~90–110 tok/s`, `3.01–3.34` MTP tok/step).

---

## Attribution & License

* Licensed under the **[Apache License, Version 2.0](LICENSE)**.
* `mtp_draft_vocab` and `vision_cpu_offload` were adapted from original static vLLM patches in [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) by Morten Henrichsen (`@mhenrichsen`) and contributors, converted into non-destructive runtime monkey patches and updated for `vllm.models.qwen4_exp`, `compressed-tensors` / Humming, and `INC` / AutoRound.
