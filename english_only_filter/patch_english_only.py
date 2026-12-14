# SPDX-License-Identifier: Apache-2.0
"""
Runtime Monkey Patch for vLLM (v0.35.0+): Qwen 4 English / Math-Only Token Filter.

Behavior:
    Masks ~105,081 / 248,320 foreign-script tokens (CJK, Hangul, Kana, Cyrillic,
    Arabic, Indic, Thai, etc.) to `-inf` inside both `Qwen4ExpForCausalLM.compute_logits`
    (which also backs `Qwen4ExpForConditionalGeneration`) and `Qwen4ExpMTP.compute_logits`
    before top_k / top_p sampling.

    Preserves:
        - English, code syntax, special tokens, and partial UTF-8 byte fragments (`\ufffd`)
        - Basic Latin, Latin-1, and Latin Extended-A (`0x0041..0x017F`)
        - Greek & Coptic (`0x0370..0x03FF`) for math/physics symbols
        - Superscripts/Subscripts (`0x2070..0x209F`), Letterlike (`0x2100..0x214F`),
          and Mathematical Alphanumeric Symbols (`0x1D400..0x1D7FF`)
        - Box-drawing, punctuation, symbols, and emojis

Environment Variables:
    ENGLISH_ONLY_OUTPUT: `"1"` enables masking; defaults to `"0"` so offline Step-4
        MTP dataset extraction and unfiltered eval baselines remain unaffected.

Load Order Requirement:
    Must be applied AFTER `patch_vllm_mtp.apply_mtp_draft_patch()` so the filter masks
    logits after `Qwen4ExpMTP` scatters `draft_lm_head` outputs into the 248k tensor.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import tempfile
import unicodedata
from typing import Optional

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.english_only")

_PATCHED = False
_MASK_CACHE: dict[tuple[str, int], torch.Tensor] = {}

# CJK Radicals/Punctuation, Hiragana, Katakana, Bopomofo, Hangul, CJK Compat,
# Fullwidth/Halfwidth forms, and CJK Ext-B..F.
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u2e80-\u33ff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\U00020000-\U0002ebef]"
)


def _is_enabled() -> bool:
    return os.getenv("ENGLISH_ONLY_OUTPUT", "0") == "1"


def _is_allowed_letter(cp: int) -> bool:
    """Allow Latin, Greek, and Unicode mathematical letter blocks."""
    return (
        0x0041 <= cp <= 0x017F        # Basic Latin + Latin-1 + Latin Extended-A
        or 0x0370 <= cp <= 0x03FF     # Greek & Coptic (math/physics symbols)
        or 0x2070 <= cp <= 0x209F     # Superscripts & Subscripts (ⁿ, ᵢ, ₓ...)
        or 0x2100 <= cp <= 0x214F     # Letterlike Symbols (ℝ, ℤ, ℕ, ℂ, ℓ, ℏ, ℵ...)
        or 0x1D400 <= cp <= 0x1D7FF   # Mathematical Alphanumeric Symbols
    )


def _is_foreign_token(s: str) -> bool:
    """Return True if decoded token text contains disallowed non-Latin/non-math script."""
    # Keep empty strings, partial UTF-8 byte tokens (\ufffd), and pure ASCII
    if not s or "\ufffd" in s or s.isascii():
        return False
    if _FOREIGN_SCRIPT_RE.search(s):
        return True
    for ch in s:
        cp = ord(ch)
        if cp < 128:
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("L") and not _is_allowed_letter(cp):
            return True
        if cat == "Nd" and not (0x1D7CE <= cp <= 0x1D7FF):
            return True
    return False


def get_english_only_ban_mask(tokenizer_source: str, vocab_size: int) -> torch.Tensor:
    """Build or load the cached static boolean mask of shape `[vocab_size]` on CPU."""
    cache_key = (os.path.normpath(tokenizer_source), int(vocab_size))
    cached = _MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    sig = hashlib.sha1(
        f"{cache_key[0]}:{cache_key[1]}:english_only_v1".encode("utf-8")
    ).hexdigest()[:12]
    tmp_pt = os.path.join(tempfile.gettempdir(), f"qwen4_english_only_mask_{sig}.pt")

    if os.path.isfile(tmp_pt):
        try:
            mask = torch.load(tmp_pt, map_location="cpu", weights_only=True)
            if (
                isinstance(mask, torch.Tensor)
                and mask.shape == (vocab_size,)
                and mask.dtype == torch.bool
            ):
                _MASK_CACHE[cache_key] = mask
                return mask
        except Exception:
            pass

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        tokenizer_source, trust_remote_code=True, local_files_only=True
    )
    special_ids = set(int(i) for i in getattr(tok, "all_special_ids", []) or [])
    max_tid = min(int(vocab_size), len(tok))

    mask = torch.zeros(vocab_size, dtype=torch.bool)
    banned_count = 0
    for tid in range(max_tid):
        if tid in special_ids:
            continue
        try:
            s = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if _is_foreign_token(s):
            mask[tid] = True
            banned_count += 1

    tmp_write = f"{tmp_pt}.{os.getpid()}.tmp"
    try:
        torch.save(mask, tmp_write)
        os.replace(tmp_write, tmp_pt)
    except Exception:
        pass

    _MASK_CACHE[cache_key] = mask
    logger.info(
        "[ENGLISH_ONLY_OUTPUT] Built static foreign-script mask: %d/%d tokens masked from %s",
        banned_count,
        vocab_size,
        tokenizer_source,
    )
    return mask


def _resolve_tokenizer_source(vllm_config) -> Optional[str]:
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return None
    return getattr(model_cfg, "tokenizer", None) or getattr(model_cfg, "model", None)


def _wrap_model_cls(cls) -> None:
    if getattr(cls, "_english_only_patched", False):
        return

    orig_init = cls.__init__
    orig_compute_logits = cls.compute_logits

    @functools.wraps(orig_init)
    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not _is_enabled():
            self.register_buffer("_english_only_ban_mask", None, persistent=False)
            return
        tok_src = _resolve_tokenizer_source(getattr(self, "vllm_config", None))
        vocab_size = int(getattr(getattr(self, "config", None), "vocab_size", 0) or 0)
        if tok_src and vocab_size > 0:
            mask_cpu = get_english_only_ban_mask(tok_src, vocab_size)
            self.register_buffer("_english_only_ban_mask", mask_cpu, persistent=False)

    @functools.wraps(orig_compute_logits)
    def _patched_compute_logits(self, *args, **kwargs):
        logits = orig_compute_logits(self, *args, **kwargs)
        if logits is not None and getattr(self, "_english_only_ban_mask", None) is not None:
            m = self._english_only_ban_mask
            if m.device != logits.device:
                m = m.to(device=logits.device)
                self._english_only_ban_mask = m
            v = logits.shape[-1]
            if m.shape[0] != v:
                m = m[:v]
            logits.masked_fill_(m, float("-inf"))
        return logits

    cls.__init__ = _patched_init
    cls.compute_logits = _patched_compute_logits
    cls._english_only_patched = True


def apply_english_only_patch() -> None:
    """Idempotently wrap `Qwen4ExpForCausalLM` and `Qwen4ExpMTP` `compute_logits`."""
    global _PATCHED
    if _PATCHED:
        return

    import vllm.models.qwen4_exp as qwen4_exp

    for cls_name in ("Qwen4ExpForCausalLM", "Qwen4ExpMTP"):
        cls = getattr(qwen4_exp, cls_name, None)
        if cls is not None:
            _wrap_model_cls(cls)

    if _is_enabled():
        logger.info("[ENGLISH_ONLY_OUTPUT] Active on Qwen4ExpForCausalLM + Qwen4ExpMTP")
    _PATCHED = True
