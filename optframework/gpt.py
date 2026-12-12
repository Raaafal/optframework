"""GPT-style language models for the LM benchmark.

A thin wrapper over HuggingFace GPT-2 -- the canonical, widely-recognised language-model
benchmark family -- exposing the exact ``forward(x) -> logits`` contract the framework's
trainer and sharpness methods already expect, so that *every* optimizer and *every* sharpness
method composes with a 355M-parameter LM with no special-casing:

* the wrapper takes a ``(B, T)`` batch of token ids and returns **flattened** ``(B*T, vocab)``
  logits, so the existing classification machinery -- :class:`~torch.nn.CrossEntropyLoss`,
  ``argmax`` next-token accuracy, and the SAF/MESA KL over the class dimension -- works
  unchanged, treating each of the ``B*T`` token positions as one "sample" over ``vocab`` classes;
* the forward runs under **bf16 autocast** on CUDA (GPT-2-medium is GPU-bound; this is where the
  fine-tuning throughput comes from), and bf16 needs no ``GradScaler``. On CPU (the test-suite)
  autocast is a no-op. Note that the logits leave this wrapper in bf16, so the trainer's
  ``CrossEntropyLoss`` -- which runs outside any autocast context -- returns a **bf16** scalar,
  not fp32. Evaluation losses are therefore quantised to the bf16 grid; the resulting
  resolution on reported perplexity is characterised in ``study_limitations.md`` (2.8).

GPT-2 has no BatchNorm, so SAM's running-stats trick is a no-op; LayerNorm is unaffected. The
KL/SOAP optimizers route GPT-2's 2-D weight matrices to the second-order optimizer and the rest
to AdamW exactly as for the vision models.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

__all__ = ["build_lm_model", "LM_MODELS", "list_lm_models", "lm_max_batch", "LM_MAX_BATCH"]

# Optional Hugging Face revision (commit hash, tag or branch) for the pretrained GPT-2 weights.
GPT2_REVISION_ENV = "OPTFRAMEWORK_GPT2_REVISION"

# Canonical GPT-2 family configurations, plus a tiny config used *only* by the test-suite (random
# init, no download). ``hf`` is the HuggingFace id for loading pretrained weights.
LM_MODELS: dict[str, dict] = {
    "gpt2":        dict(hf="gpt2",        n_layer=12, n_head=12, n_embd=768),    # 124M
    "gpt2-medium": dict(hf="gpt2-medium", n_layer=24, n_head=16, n_embd=1024),   # 355M
    "gpt2-large":  dict(hf="gpt2-large",  n_layer=36, n_head=20, n_embd=1280),   # 774M
    "gpt2-test":   dict(hf=None,          n_layer=2,  n_head=2,  n_embd=32),      # tiny, tests only
}


def list_lm_models():
    return sorted(LM_MODELS)


# Largest memory-safe per-GPU micro-batch on a 94GB H100, per model scale. Sized for the most
# memory-hungry method (MESA holds an extra model copy) with bf16 + 2-pass SAM; the
# `llm-h100-quick` trial run confirms/raises these. A single configured batch can't both fill
# a 124M and fit a 774M on one GPU.
LM_MAX_BATCH: dict[str, int] = {
    "gpt2": 40, "gpt2-medium": 24, "gpt2-large": 12, "gpt2-test": 8,
}


def lm_max_batch(name: str, default: int = 16) -> int:
    """Largest memory-safe per-GPU batch for an LM model on a 94GB H100."""
    return LM_MAX_BATCH.get(name, default)


class GPTLanguageModel(nn.Module):
    """Wrap a HuggingFace causal-LM core into the framework's ``(B,T) -> (B*T, vocab)`` contract."""

    def __init__(self, core: nn.Module, vocab_size: int, block_size: int):
        super().__init__()
        self.core = core
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) token ids -> (B*T, vocab) logits. bf16 autocast on CUDA is the throughput knob.
        use_amp = x.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = self.core(input_ids=x).logits          # (B, T, vocab)
        return logits.reshape(-1, logits.size(-1))


def build_lm_model(name: str, vocab_size: int, block_size: int = 1024, pretrained: bool = True,
                   use_compile: bool = False, **_) -> GPTLanguageModel:
    """Build a GPT-2 language model by registry name.

    ``pretrained=True`` loads the official GPT-2 weights for fine-tuning (the regime this
    benchmark studies); ``pretrained=False`` (or the ``gpt2-test`` config, which has no pretrained
    checkpoint) initialises from scratch. ``vocab_size`` should match the tokenizer (50257 for the
    GPT-2 BPE); the embedding is resized only if it differs from the checkpoint's.
    """
    from transformers import GPT2Config, GPT2LMHeadModel  # lazy: keeps base imports torch-only

    if name not in LM_MODELS:
        raise KeyError(f"Unknown LM model '{name}'. Available: {list_lm_models()}")
    spec = LM_MODELS[name]
    vocab_size = int(vocab_size) if vocab_size else 50257

    def _kw():  # request the fast SDPA (flash) attention kernel where the transformers build supports it
        try:
            from transformers import GPT2LMHeadModel as _G  # noqa: F401
            return dict(attn_implementation="sdpa")
        except Exception:
            return {}

    if pretrained and spec["hf"]:
        # Optional pin (a hub commit, tag or branch); the commit actually loaded is recorded below.
        rev = os.environ.get(GPT2_REVISION_ENV) or None
        kw = {"revision": rev} if rev else {}
        try:
            try:
                core = GPT2LMHeadModel.from_pretrained(spec["hf"], **kw, **_kw())
            except TypeError:
                core = GPT2LMHeadModel.from_pretrained(spec["hf"], **kw)
        except OSError as e:
            raise OSError(f"could not load the pretrained {spec['hf']} weights ({e}). The first load "
                          f"needs network access to huggingface.co (later loads use the local "
                          f"Hugging Face cache); pass --no-pretrained to train from scratch.") from e
        if vocab_size != core.config.vocab_size:
            core.resize_token_embeddings(vocab_size)
        provenance = {"hf_model": spec["hf"], "requested_revision": rev,
                      "commit": getattr(core.config, "_commit_hash", None)}
    else:
        cfg = GPT2Config(vocab_size=vocab_size, n_positions=block_size, n_ctx=block_size,
                         n_layer=spec["n_layer"], n_head=spec["n_head"], n_embd=spec["n_embd"])
        if vocab_size <= cfg.eos_token_id:
            # A small test vocabulary (the synthetic token stream): GPT-2's begin/end-of-text id
            # 50256 lies outside it, which transformers warns about on every build. Generation is
            # never used here, so point both at the last id of the vocabulary.
            cfg.bos_token_id = cfg.eos_token_id = vocab_size - 1
        try:
            core = GPT2LMHeadModel(cfg, **_kw())
        except TypeError:
            core = GPT2LMHeadModel(cfg)
        provenance = {"hf_model": None, "random_init": True}

    core.config.use_cache = False           # training: no KV cache
    # gpt2-large + a 2-pass SAM variant (looksam/msam/mesa carry an extra full-param buffer) + a
    # second-order optimiser (soap/kl, fp32 preconditioner state) peaks RIGHT at the 93 GiB H100 limit
    # and OOMs. Activation checkpointing recomputes layer activations in the backward pass instead of
    # storing them: ~15GB less activation high-water mark for ~20% extra compute, and it is
    # mathematically transparent (identical gradients -> identical results). Only the largest scale is
    # tight; gpt2/gpt2-medium (already complete) are left untouched. use_reentrant=False is REQUIRED
    # here: it preserves the forward()'s bf16 autocast on recompute AND supports the headline's Hessian
    # probe (create_graph=True double-backward), which the reentrant variant breaks.
    if name == "gpt2-large":
        try:
            core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:                   # older transformers without the kwargs argument
            core.gradient_checkpointing_enable()
    # Recorded with the run (metadata.model_provenance): the setting changes a run's time and
    # memory, not its numbers, and the first 774M runs of the published study were made before it
    # was switched on (study_limitations.md section 6.8).
    provenance["activation_checkpointing"] = bool(
        getattr(core, "is_gradient_checkpointing", name == "gpt2-large"))
    model = GPTLanguageModel(core, vocab_size=vocab_size, block_size=block_size)
    model.provenance = provenance
    if use_compile:
        try:
            model = torch.compile(model)    # ~1.3-2x on the H100s; lazily compiled on the first step
        except Exception:
            pass                            # eager fallback -- compile is an optimization, not required
    return model
