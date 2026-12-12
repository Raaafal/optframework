"""Optimizer registry.

Exposes a single ``build_optimizer(name, params, **hparams)`` entry point so that
swapping optimizers is a one-word change. AdamW and SGD come from PyTorch; SOAP is
vendored from its official repository (``_soap.py``). The KL optimizers' upstream
specifies no license, so ``_kl.py`` is not distributed with this repository --
``python -m optframework.fetch_kl`` downloads it from the authors' repository
(see ``THIRD_PARTY_NOTICES.md``).

The KL optimizers only support parameters that squeeze to 2D/3D tensors, so the KL
builders wrap a :class:`HybridOptimizer` that routes the eligible parameters to the KL
optimizer and everything else (1D norms/biases, 4D conv kernels) to AdamW. This mirrors
how second-order optimizers are used in practice.
"""
from __future__ import annotations

import torch
from torch.optim import SGD, AdamW

from ._soap import SOAP

__all__ = ["OPTIMIZERS", "build_optimizer", "list_optimizers", "set_lr", "HybridOptimizer"]

_KL_MISSING = (
    "The KL optimizers (kl-soap, kl-shampoo) are not bundled with this repository: "
    "their upstream (github.com/yorkerlin/KL-Methods) specifies no license, so the "
    "file cannot be redistributed. Run `python -m optframework.fetch_kl` once to "
    "download the official implementation directly from the authors' repository "
    "(see THIRD_PARTY_NOTICES.md)."
)


class HybridOptimizer:
    """Drives several sub-optimizers (each owning a disjoint set of parameters) as one."""

    def __init__(self, sub_optimizers):
        self.optimizers = [o for o in sub_optimizers if o is not None]
        assert self.optimizers, "HybridOptimizer needs at least one sub-optimizer"

    @property
    def param_groups(self):
        # Live references, so a learning-rate scheduler writing group['lr'] reaches the
        # underlying optimizers.
        return [g for o in self.optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        for o, sd in zip(self.optimizers, state_dict["optimizers"]):
            o.load_state_dict(sd)


def _kl_eligible(p: torch.Tensor, max_dim: int = 10000) -> bool:
    """KLOpt squeezes the gradient and only supports the resulting 2D/3D tensors. We also skip any
    side larger than ``max_dim`` (e.g. GPT-2's ~50k-row token embedding): a per-side
    eigendecomposition of such a dimension is intractable and crashes cuSOLVER on the LM, so those
    parameters fall back to AdamW -- exactly as SOAP skips dimensions past ``max_precond_dim``."""
    q = p.squeeze()
    return q.dim() in (2, 3) and max(q.shape) <= max_dim


def _build_adamw(params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, **_):
    return AdamW(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)


def _build_sgd(params, lr=0.1, weight_decay=0.0, momentum=0.9, nesterov=False, **_):
    return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)


def _build_soap(params, lr=3e-3, weight_decay=0.01, betas=(0.95, 0.95), eps=1e-8,
                precondition_frequency=10, shampoo_beta=-1.0, max_precond_dim=10000,
                precondition_1d=False, normalize_grads=False, merge_dims=False, **_):
    return SOAP(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                precondition_frequency=precondition_frequency, shampoo_beta=shampoo_beta,
                max_precond_dim=max_precond_dim, precondition_1d=precondition_1d,
                normalize_grads=normalize_grads, merge_dims=merge_dims)


def _build_kl(using_klsoap):
    def build(params, lr=3e-3, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-8,
              precondition_frequency=10, shampoo_beta=-1.0, normalize_grads=False,
              init_factor=0.1, using_damping=False, using_clamping=True,
              max_clamp_value=4000, cast_dtype=torch.float32, **_):
        try:
            from ._kl import KLOpt
        except ImportError as e:
            raise RuntimeError(_KL_MISSING) from e
        params = list(params)
        kl_params = [p for p in params if _kl_eligible(p)]
        rest = [p for p in params if not _kl_eligible(p)]
        subs = []
        if kl_params:
            subs.append(KLOpt(
                kl_params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                precondition_frequency=precondition_frequency, shampoo_beta=shampoo_beta,
                using_klsoap=using_klsoap, normalize_grads=normalize_grads,
                init_factor=init_factor, using_damping=using_damping,
                using_clamping=using_clamping, max_clamp_value=max_clamp_value,
                cast_dtype=cast_dtype,
            ))
        if rest:
            subs.append(_build_adamw(rest, lr=lr, weight_decay=weight_decay, eps=eps))
        return HybridOptimizer(subs)

    return build


OPTIMIZERS = {
    "adamw": _build_adamw,
    "sgd": _build_sgd,
    "soap": _build_soap,
    "kl-soap": _build_kl(using_klsoap=True),
    "kl-shampoo": _build_kl(using_klsoap=False),
}


def build_optimizer(name: str, params, **hparams):
    """Construct an optimizer by registry name. ``params`` is an iterable of parameters."""
    if name not in OPTIMIZERS:
        raise KeyError(f"Unknown optimizer '{name}'. Available: {sorted(OPTIMIZERS)}")
    return OPTIMIZERS[name](params, **hparams)


def list_optimizers():
    return sorted(OPTIMIZERS)


def set_lr(optimizer, lr: float):
    """Set the learning rate on every parameter group (works for HybridOptimizer too)."""
    for group in optimizer.param_groups:
        group["lr"] = lr
