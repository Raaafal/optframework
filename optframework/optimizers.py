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

Two opt-in settings of the KL builders change that routing; with neither set the builders do
exactly what the published runs did (``study_limitations.md`` section 6.1 and 6.2):

* ``kernel_view="matrix"`` hands every 4D convolution kernel to the KL optimizer as the
  ``(out, in*kh*kw)`` matrix its layer applies to unfolded patches, so convolutional models are
  preconditioned too and the routing no longer depends on the number of input channels;
* ``fallback_lr`` / ``fallback_weight_decay`` give the AdamW fallback its own learning rate and
  weight decay instead of the KL optimizer's.

A hyperparameter that an optimizer does not take is an error (:func:`check_hparams`), not a
silent no-op: a misspelt or misplaced key would otherwise be recorded as applied.
"""
from __future__ import annotations

import inspect
import warnings

import torch
from torch.optim import SGD, AdamW

from ._soap import SOAP

__all__ = ["OPTIMIZERS", "build_optimizer", "check_hparams", "list_optimizers", "set_lr",
           "HybridOptimizer", "KERNEL_VIEWS"]

_KL_MISSING = (
    "The KL optimizers (kl-soap, kl-shampoo) are not bundled with this repository: "
    "their upstream (github.com/yorkerlin/KL-Methods) specifies no license, so the "
    "file cannot be redistributed. Run `python -m optframework.fetch_kl` once to "
    "download the official implementation directly from the authors' repository "
    "(see THIRD_PARTY_NOTICES.md)."
)


class KLUnavailableError(RuntimeError):
    """The KL optimizers were requested but ``_kl.py`` has not been fetched."""


class HybridOptimizer:
    """Drives several sub-optimizers (each owning a disjoint set of parameters) as one.

    It is not a ``torch.optim.Optimizer``, so torch's learning-rate schedulers do not accept it;
    the trainer schedules every optimizer with :func:`set_lr`, which writes ``group["lr"]``.

    ``views`` lists ``(parameter, view)`` pairs for parameters that a sub-optimizer holds through a
    reshaped view sharing the parameter's storage (the KL builders' ``kernel_view``). The view is
    what the sub-optimizer updates, in place; this class hands it the parameter's gradient before
    each step and clears the parameter's own gradient in :meth:`zero_grad`, which the
    sub-optimizer, knowing only the view, cannot do."""

    def __init__(self, sub_optimizers, views=()):
        self.optimizers = [o for o in sub_optimizers if o is not None]
        assert self.optimizers, "HybridOptimizer needs at least one sub-optimizer"
        self.views = list(views)

    @property
    def param_groups(self):
        # Live references, so writing group['lr'] (as set_lr does) reaches the underlying
        # optimizers.
        return [g for o in self.optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)
        for p, q in self.views:
            q.grad = None
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self, closure=None):
        """Evaluate ``closure`` once (with gradients enabled, as torch's optimizers do), then step
        every sub-optimizer; returns the closure's loss."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for p, q in self.views:
            q.grad = None if p.grad is None else p.grad.reshape(q.shape)
        for o in self.optimizers:
            o.step()
        return loss

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        if len(state_dict["optimizers"]) != len(self.optimizers):
            raise ValueError(f"state_dict holds {len(state_dict['optimizers'])} sub-optimizers, "
                             f"this HybridOptimizer has {len(self.optimizers)}")
        for o, sd in zip(self.optimizers, state_dict["optimizers"]):
            o.load_state_dict(sd)


def _kl_eligible(p: torch.Tensor, max_dim: int = 10000) -> bool:
    """KLOpt squeezes the gradient and only supports the resulting 2D/3D tensors. We also skip any
    side larger than ``max_dim`` (e.g. GPT-2's ~50k-row token embedding): a per-side
    eigendecomposition of such a dimension is intractable and crashes cuSOLVER on the LM, so those
    parameters fall back to AdamW -- exactly as SOAP skips dimensions past ``max_precond_dim``."""
    q = p.squeeze()
    return q.dim() in (2, 3) and max(q.shape) <= max_dim


KERNEL_VIEWS = ("none", "matrix")


def _matrix_view(p: torch.Tensor):
    """The ``(out, in*kh*kw)`` matrix view of a 4D convolution kernel, sharing its storage, when
    the KL optimizer can take it (:func:`_kl_eligible`); ``None`` for every other tensor, which is
    then routed as without a view."""
    if p.dim() != 4:
        return None
    q = p.detach().view(p.shape[0], -1)
    return q if _kl_eligible(q) else None


def _build_adamw(params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):
    return AdamW(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)


def _build_sgd(params, lr=0.1, weight_decay=0.0, momentum=0.9, nesterov=False):
    return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)


def _build_soap(params, lr=3e-3, weight_decay=0.01, betas=(0.95, 0.95), eps=1e-8,
                precondition_frequency=10, shampoo_beta=-1.0, max_precond_dim=10000,
                precondition_1d=False, normalize_grads=False, merge_dims=False):
    return SOAP(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                precondition_frequency=precondition_frequency, shampoo_beta=shampoo_beta,
                max_precond_dim=max_precond_dim, precondition_1d=precondition_1d,
                normalize_grads=normalize_grads, merge_dims=merge_dims)


def _import_kl():
    """Import ``_kl.KLOpt`` after checking the file is one this framework produced: the current
    ``fetch_kl`` result, or (with a warning) the earlier one the published runs used. A missing
    file raises :class:`KLUnavailableError`; a modified or truncated one a clear error, never an
    untranslated ``SyntaxError``."""
    import hashlib
    import os

    from . import fetch_kl

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kl.py")
    if not os.path.exists(path):
        raise KLUnavailableError(_KL_MISSING)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    if digest == fetch_kl.RESULT_SHA256_V1:
        warnings.warn(
            "optframework/_kl.py is the earlier fetch_kl result: a non-finite gradient on the "
            "first step leaves its preconditioner uninitialised and the next step fails. Run "
            "`python -m optframework.fetch_kl` to upgrade it in place (no download needed); "
            "every finite-gradient step computes the same either way.", stacklevel=3)
    elif digest != fetch_kl.RESULT_SHA256:
        raise RuntimeError(
            f"optframework/_kl.py does not match the checksum fetch_kl verifies (sha256 "
            f"{digest[:12]}...): it was modified or only partly written. Re-create it with "
            f"`python -m optframework.fetch_kl --force`.")
    try:
        from ._kl import KLOpt
    except ImportError as e:
        raise KLUnavailableError(_KL_MISSING) from e
    return KLOpt


def _build_kl(using_klsoap):
    def build(params, lr=3e-3, weight_decay=0.01, betas=None, eps=1e-8,
              precondition_frequency=10, shampoo_beta=-1.0, normalize_grads=False,
              init_factor=0.1, using_damping=False, using_clamping=True,
              max_clamp_value=4000, cast_dtype=torch.float32,
              kernel_view="none", fallback_lr=None, fallback_weight_decay=None):
        """``kernel_view``, ``fallback_lr`` and ``fallback_weight_decay`` are this framework's
        routing options (module docstring), not arguments of the upstream optimizer; at their
        defaults the builder does what the published runs did."""
        if kernel_view not in KERNEL_VIEWS:
            raise ValueError(f"kernel_view must be one of {KERNEL_VIEWS}, got {kernel_view!r}")
        if fallback_lr is not None and not fallback_lr > 0:
            raise ValueError(f"fallback_lr must be a positive number or None, got {fallback_lr!r}")
        if fallback_weight_decay is not None and not fallback_weight_decay >= 0:
            raise ValueError(f"fallback_weight_decay must be a non-negative number or None, got "
                             f"{fallback_weight_decay!r}")
        KLOpt = _import_kl()
        params = list(params)
        kl_params, rest, views = [], [], []
        for p in params:
            q = _matrix_view(p) if kernel_view == "matrix" else None
            if q is not None:
                kl_params.append(q)
                views.append((p, q))
            elif _kl_eligible(p):
                kl_params.append(p)
            else:
                rest.append(p)
        subs = []
        if kl_params:
            subs.append(KLOpt(
                kl_params, lr=lr, betas=tuple(betas) if betas is not None else (0.9, 0.98),
                eps=eps, weight_decay=weight_decay,
                precondition_frequency=precondition_frequency, shampoo_beta=shampoo_beta,
                using_klsoap=using_klsoap, normalize_grads=normalize_grads,
                init_factor=init_factor, using_damping=using_damping,
                using_clamping=using_clamping, max_clamp_value=max_clamp_value,
                cast_dtype=cast_dtype,
            ))
        if rest:
            # The AdamW fallback keeps AdamW's own betas (0.9, 0.999) unless betas are set
            # explicitly, in which case both groups use them. (The KL default (0.9, 0.98) is the
            # KL optimizer's own; it is not passed on.) Every group is recorded in the run's
            # metadata, and the fallback's settings in the index's fallback.* columns.
            fb = {} if betas is None else {"betas": tuple(betas)}
            fb_lr = lr if fallback_lr is None else fallback_lr
            fb_wd = weight_decay if fallback_weight_decay is None else fallback_weight_decay
            fallback = _build_adamw(rest, lr=fb_lr, weight_decay=fb_wd, eps=eps, **fb)
            if fallback_lr is not None and subs:
                # The trainer schedules one rate, the KL group's; set_lr gives this group that
                # rate times lr_scale, so the fallback follows the same schedule from its own
                # base rate. (Alone, without a KL group, the fallback is the scheduled group.)
                for group in fallback.param_groups:
                    group["lr_scale"] = fb_lr / lr
            subs.append(fallback)
        return HybridOptimizer(subs, views=views)

    return build


OPTIMIZERS = {
    "adamw": _build_adamw,
    "sgd": _build_sgd,
    "soap": _build_soap,
    "kl-soap": _build_kl(using_klsoap=True),
    "kl-shampoo": _build_kl(using_klsoap=False),
}


def _accepted(name: str) -> list[str]:
    sig = inspect.signature(OPTIMIZERS[name])
    return [p for p in sig.parameters if p != "params"]


def check_hparams(name: str, hparams: dict) -> None:
    """Raise ``KeyError`` for an unknown optimizer and ``ValueError`` for a hyperparameter it
    does not take, naming the ones it does."""
    if name not in OPTIMIZERS:
        raise KeyError(f"Unknown optimizer '{name}'. Available: {sorted(OPTIMIZERS)}")
    accepted = _accepted(name)
    unknown = sorted(set(hparams) - set(accepted))
    if unknown:
        raise ValueError(f"optimizer '{name}' does not take hyperparameter(s) {unknown}; "
                         f"it takes: {', '.join(accepted)}")


def build_optimizer(name: str, params, **hparams):
    """Construct an optimizer by registry name. ``params`` is an iterable of parameters."""
    check_hparams(name, hparams)
    return OPTIMIZERS[name](params, **hparams)


def list_optimizers():
    return sorted(OPTIMIZERS)


def set_lr(optimizer, lr: float):
    """Set the learning rate on every parameter group (works for HybridOptimizer too). A group
    that carries ``lr_scale`` (a KL optimizer's fallback built with its own ``fallback_lr``) gets
    ``lr * lr_scale``; every other group gets ``lr`` itself."""
    for group in optimizer.param_groups:
        scale = group.get("lr_scale")
        group["lr"] = lr if scale is None else lr * scale
