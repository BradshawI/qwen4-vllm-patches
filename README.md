# Qwen 4 Runtime Monkey Patches for vLLM (`v0.35.0+`)

Non-destructive, in-memory monkey patches for serving quantized **`Qwen/Qwen4-35B-A3B`** (`Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP`) on vLLM without modifying `site-packages`.

All patches are applied automatically on interpreter startup in both the API server and spawned tensor-parallel worker processes (`VLLM_WORKER_MULTIPROC_METHOD=spawn`) via `PYTHONPATH` and `mtp_draft_vocab/sitecustomize.py`.

---

## Directory Layout

```text
vLLM_Patches/qwen4/
├── README.md
├── mtp_draft_vocab/
│   ├── sitecustomize.py             # Entrypoint: inserts all 5 patch dirs & applies in order
│   └── patch_vllm_mtp.py            # Truncated 49,152-vocab MTP draft head (`draft_lm_head`)
├── quantized_embedding/
│   └── patch_quantized_embedding.py # Quantized `VocabParallelEmbedding` (Humming + Marlin)
├── vision_cpu_offload/
│   └── patch_vision_offload.py      # Dedicated pinned-RAM offload for `Qwen3_VisionTransformer`
├── quantized_lora_compat/
│   └── patch_quantized_lora.py      # `--enable-lora` support for quantized heads (lazy hook)
└── english_only_filter/
    └── patch_english_only.py        # Optional `-inf` logit mask for non-Latin/non-math scripts
