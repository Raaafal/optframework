"""Sharpness-aware training methods, exposed through one tiny interface.

Every method is a :class:`SharpnessMethod` wrapping a *base optimizer* (AdamW, SOAP, ...)
and implementing a single training step::

    loss_value, logits = method.step(x, y, loss_fn, idx)

This makes the optimizer and the sharpness method fully orthogonal: any method composes
with any optimizer. The perturbation maths follow these references:
  * SAM / ASAM   -- https://github.com/davda54/sam (Foret et al. 2021; Kwon et al. 2021)
  * LookSAM      -- Liu et al. 2022 (arXiv:2203.02714), Algorithm 1; conventions as in
                    the unofficial optimizer/looksam.py of github.com/MarlonBecker/MSAM
  * Momentum-SAM -- Becker et al. (NeurIPS 2025); github.com/MarlonBecker/MSAM
  * SAF / MESA   -- Du et al. (NeurIPS 2022, arXiv:2205.14083); github.com/AngusDujw/SAF

Provenance (details in THIRD_PARTY_NOTICES.md, which ships with the package): SAM, ASAM and
the BatchNorm helpers below are adapted from github.com/davda54/sam (MIT License, Copyright (c)
2021 David Samuel; the full notice is in THIRD_PARTY_NOTICES.md). SAF and MESA are adapted
from github.com/AngusDujw/SAF (Apache-2.0) and changed as listed in THIRD_PARTY_NOTICES.md
section D. Momentum-SAM and LookSAM contain no code from github.com/MarlonBecker/MSAM
(GPL-3.0; section B).

SAF and MESA are not perturbation methods: they add a KL trajectory-loss that penalises how
fast the network's outputs change, approximating sharpness for free.

A hyperparameter a method does not take is an error (:func:`check_hparams`), not a silent no-op.
"""
from __future__ import annotations

import copy
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SharpnessMethod", "SAM_METHODS", "build_method", "check_hparams", "list_methods",
           "method_hparams", "effective_hparams"]

# Constructor arguments that are run context, supplied by the trainer, not hyperparameters.
_CONTEXT = ("num_classes", "num_train", "device", "kl_dtype")


def _disable_running_stats(model):
    """Freeze BatchNorm running statistics for an extra forward pass (davda54's trick)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.backup_momentum = m.momentum
            m.momentum = 0.0


def _enable_running_stats(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and hasattr(m, "backup_momentum"):
            m.momentum = m.backup_momentum


class SharpnessMethod:
    """Base class. Subclasses implement :meth:`step`."""

    requires_index = False  # SAF needs per-sample indices; everything else ignores them.

    def __init__(self, model, base_optimizer, num_classes=None, num_train=None,
                 device=None, kl_dtype=None):
        self.model = model
        self.opt = base_optimizer
        self.num_classes = num_classes
        self.num_train = num_train
        self.device = device or next(model.parameters()).device
        # dtype the KL trajectory term computes in (None: the logits' own dtype). The trainer sets
        # float32 for an fp32_lm_loss run, whose language-model logits come out of autocast as
        # bfloat16.
        self.kl_dtype = kl_dtype
        self.epoch = 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        # Empirical compute accounting: how many forward / backward passes (and sample-passes) the
        # method actually performs. Lets the framework report each method's real cost vs. ERM.
        self.n_forward = self.n_backward = 0
        self.forward_samples = self.backward_samples = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _count_passes(self, n_forward: int, n_backward: int, batch_size: int):
        self.n_forward += n_forward
        self.n_backward += n_backward
        self.forward_samples += n_forward * batch_size
        self.backward_samples += n_backward * batch_size

    def effective_hparams(self) -> dict:
        """Resolved hyperparameters actually in effect (including defaults the user never set),
        so they can be logged for the record. Subclasses override; ERM has none."""
        return {}

    def step(self, x, y, loss_fn, idx=None):
        raise NotImplementedError

    @torch.no_grad()
    def _grad_norm(self, adaptive=False):
        norms = [((p.abs() * p.grad) if adaptive else p.grad).norm(2)
                 for p in self.params if p.grad is not None]
        return torch.norm(torch.stack(norms), 2) if norms else torch.zeros((), device=self.device)


class ERM(SharpnessMethod):
    """Empirical risk minimisation: a plain forward/backward/step (no sharpness term)."""

    def step(self, x, y, loss_fn, idx=None):
        x, y = x.to(self.device), y.to(self.device)
        self.opt.zero_grad()
        logits = self.model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        self.opt.step()
        self._count_passes(1, 1, x.shape[0])
        return loss.item(), logits.detach()


def _restore(backup):
    """Put every perturbed parameter back to its saved value, bit for bit (subtracting the
    perturbation again would leave float rounding behind, as davda54/sam's ``old_p`` avoids)."""
    with torch.no_grad():
        for p, b in backup.items():
            p.copy_(b)


class SAM(SharpnessMethod):
    """Sharpness-Aware Minimisation (Foret et al. 2021). ``adaptive=True`` gives ASAM's
    scale-invariant perturbation (at SAM's default radius; the ``asam`` method defaults to the
    larger radius ASAM prefers)."""

    adaptive = False

    def __init__(self, model, base_optimizer, rho=0.05, adaptive=None, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.rho = rho
        if adaptive is not None:
            self.adaptive = bool(adaptive)

    def effective_hparams(self):
        return {"rho": self.rho, "adaptive": self.adaptive}

    def step(self, x, y, loss_fn, idx=None):
        x, y = x.to(self.device), y.to(self.device)
        # 1st pass: clean gradient (this is the reported loss).
        self.opt.zero_grad()
        logits = self.model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        # ascend to the perturbed weights w + e(w).
        scale = self.rho / (self._grad_norm(self.adaptive) + 1e-12)
        backup = {}
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                backup[p] = p.detach().clone()
                p.add_((p ** 2 if self.adaptive else 1.0) * p.grad * scale)
        # 2nd pass: gradient at the perturbed point (without touching BN stats).
        self.opt.zero_grad()
        _disable_running_stats(self.model)
        loss_fn(self.model(x), y).backward()
        _enable_running_stats(self.model)
        # return to w exactly and take the sharpness-aware step.
        _restore(backup)
        self.opt.step()
        self._count_passes(2, 2, x.shape[0])
        return loss.item(), logits.detach()


class ASAM(SAM):
    """Adaptive SAM (Kwon et al. 2021): scale-invariant perturbations; uses a larger rho.

    The perturbation is ``rho * w**2 * g / ||w * g||`` over every parameter -- the eta-free form
    of Kwon et al.'s operator ``T_w = |w|`` (the manuscript states this form), applied to biases
    and normalisation parameters as well (Kwon et al. add a small ``eta`` and, after comparing
    both, run their remaining experiments without bias normalisation; their reference code was
    not available to compare); a zero weight is therefore never perturbed."""

    adaptive = True

    def __init__(self, model, base_optimizer, rho=0.5, **kw):
        super().__init__(model, base_optimizer, rho=rho, **kw)


class LookSAM(SharpnessMethod):
    """LookSAM (Liu et al. 2022): compute the SAM ascent only every k steps and reuse the
    orthogonal 'sharpness' direction in between, for near first-order cost."""

    def __init__(self, model, base_optimizer, rho=0.1, alpha=0.7, k=5, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.rho, self.alpha, self.k = rho, alpha, k
        self.t = 0
        self.gv = {}  # normalised orthogonal direction per parameter

    def effective_hparams(self):
        return {"rho": self.rho, "alpha": self.alpha, "k": self.k}

    def step(self, x, y, loss_fn, idx=None):
        x, y = x.to(self.device), y.to(self.device)
        self.opt.zero_grad()
        logits = self.model(x)
        loss = loss_fn(logits, y)
        loss.backward()

        if self.t % self.k == 0:
            g_clean = {p: p.grad.detach().clone() for p in self.params if p.grad is not None}
            scale = self.rho / (self._grad_norm() + 1e-12)
            backup = {p: p.detach().clone() for p in g_clean}
            with torch.no_grad():
                for p in g_clean:
                    p.add_(g_clean[p] * scale)
            self.opt.zero_grad()
            _disable_running_stats(self.model)
            loss_fn(self.model(x), y).backward()  # p.grad becomes the perturbed gradient g_adv
            _enable_running_stats(self.model)
            _restore(backup)
            with torch.no_grad():
                gc_norm_sq = sum(g.pow(2).sum() for g in g_clean.values()) + 1e-12
                dot = sum((p.grad * g_clean[p]).sum() for p in g_clean)
                coef = dot / gc_norm_sq
                for p in g_clean:                       # orthogonal component of g_adv
                    self.gv[p] = p.grad - coef * g_clean[p]
                gv_norm = torch.norm(torch.stack([v.norm(2) for v in self.gv.values()]), 2) + 1e-12
                for p in self.gv:
                    self.gv[p] = self.gv[p] / gv_norm
            # the update uses g_adv (already in p.grad)
        else:
            with torch.no_grad():
                gnorm = float(self._grad_norm())
                for p in self.params:
                    if p.grad is not None and p in self.gv:
                        p.grad.add_(self.gv[p], alpha=self.alpha * gnorm)

        self.opt.step()
        fb = 2 if self.t % self.k == 0 else 1   # ascent step does 2 passes; reuse steps do 1
        self._count_passes(fb, fb, x.shape[0])
        self.t += 1
        return loss.item(), logits.detach()


class MSAM(SharpnessMethod):
    """Momentum-SAM (Becker et al. 2025): perturb along the gradient-momentum direction -- a
    look-ahead that is already available, so only one forward/backward per step is needed. The
    momentum buffer accumulates ``+grad``; as in the paper (Eq. 5) and the official implementation
    (github.com/MarlonBecker/MSAM, verified directly against its own
    ``move_back_from_momentumAscent``), the gradient is evaluated at ``w - rho * v/||v||``: a step
    against the momentum, which Becker et al. find raises the loss and so serves to estimate
    sharpness. Differences from the official code: THIRD_PARTY_NOTICES.md section B."""

    def __init__(self, model, base_optimizer, rho=0.3, momentum=0.9, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.rho, self.momentum = rho, momentum
        self.v = [torch.zeros_like(p) for p in self.params]

    def effective_hparams(self):
        return {"rho": self.rho, "momentum": self.momentum}

    def step(self, x, y, loss_fn, idx=None):
        x, y = x.to(self.device), y.to(self.device)
        v_norm = torch.norm(torch.stack([v.norm(2) for v in self.v]), 2)
        scale = self.rho / (v_norm + 1e-12)
        backup = {p: p.detach().clone() for p in self.params}
        with torch.no_grad():
            for p, v in zip(self.params, self.v):
                p.sub_(v * scale)                # perturb to w - rho * v/||v|| (momentum direction)
        self.opt.zero_grad()
        logits = self.model(x)                   # one pass at the perturbed point, so the reported
        loss = loss_fn(logits, y)                # train loss/acc are at perturbed weights (1x cost)
        loss.backward()
        _restore(backup)                         # back to w exactly
        with torch.no_grad():
            for v, p in zip(self.v, self.params):
                if p.grad is not None:
                    v.mul_(self.momentum).add_(p.grad)
        self.opt.step()
        self._count_passes(1, 1, x.shape[0])
        return loss.item(), logits.detach()


def _kl_trajectory(logits, target_logits, temperature, dtype=None):
    """KL( softmax(target/T) || softmax(logits/T) ) * T^2 -- i.e. KL(teacher || student) with
    teacher = ``target_logits``, the direction used by the official SAF/MESA implementations.
    (``F.kl_div(log_softmax(student), softmax(teacher))`` evaluates exactly this.) With ``dtype``
    both logits are cast first: a bfloat16 KL between a student and a close EMA teacher is mostly
    rounding noise."""
    if dtype is not None:
        logits, target_logits = logits.to(dtype), target_logits.to(dtype)
    t = temperature
    return F.kl_div(F.log_softmax(logits / t, dim=1),
                    F.softmax(target_logits / t, dim=1),
                    reduction="none").sum(1).mean() * (t ** 2)


class SAF(SharpnessMethod):
    """Sharpness-Aware training for Free (Du et al. 2022): penalise the KL divergence between
    the current outputs and the same samples' outputs from ``lookback`` epochs ago.

    The KL term is active from epoch ``max(kl_start_epoch, lookback)`` on (epochs counted from 0,
    ``epoch >= start``). The official code gates with ``epoch > kl_start_epoch``
    (``THIRD_PARTY_NOTICES.md`` section D), so a given ``kl_start_epoch`` starts the KL term one
    epoch earlier here than upstream; the framework keeps ``>=`` so the recorded values keep the
    meaning the published runs gave them."""

    requires_index = True

    def __init__(self, model, base_optimizer, reinforce=0.16, temperature=2.0,
                 lookback=1, kl_start_epoch=1, **kw):
        # The default `reinforce` is carried over from the SAF reference configuration as read
        # when this file was written (not re-checked here; the search tunes it anyway);
        # `lookback`/`kl_start_epoch`/`temperature` are scaled down for this framework's short,
        # few-class runs (the official 300-epoch ImageNet values lookback=3, kl_start_epoch=5,
        # temperature=5 would leave a short run with no KL).
        super().__init__(model, base_optimizer, **kw)
        if not (self.num_train and self.num_classes):
            raise ValueError("SAF needs num_train and num_classes (its per-sample logit memory "
                             "is num_train x (lookback + 1) x num_classes)")
        self.reinforce, self.T, self.E = reinforce, temperature, lookback
        # The look-back target only exists once `lookback` epochs have been recorded, so never
        # start the KL term before then (it would read an unwritten, all-zeros slot), regardless
        # of the user's warmup.
        self.kl_start = max(kl_start_epoch, lookback)
        self.memory = torch.zeros(self.num_train, self.E + 1, self.num_classes, device=self.device)

    def effective_hparams(self):
        return {"reinforce": self.reinforce, "temperature": self.T,
                "lookback": self.E, "kl_start_epoch": self.kl_start}

    def step(self, x, y, loss_fn, idx):
        x, y, idx = x.to(self.device), y.to(self.device), idx.to(self.device)
        self.opt.zero_grad()
        logits = self.model(x)
        ce = loss_fn(logits, y)  # the clean task loss we report (comparable across methods)
        loss = ce
        if self.epoch >= self.kl_start:
            target = self.memory[idx, (self.epoch - self.E) % (self.E + 1)]
            loss = ce + self.reinforce * _kl_trajectory(logits, target, self.T, self.kl_dtype)
        self.memory[idx, self.epoch % (self.E + 1)] = logits.detach()
        loss.backward()  # but we optimise the augmented objective
        self.opt.step()
        self._count_passes(1, 1, x.shape[0])
        return ce.item(), logits.detach()


class MESA(SharpnessMethod):
    """Memory-Efficient Sharpness-Aware training (Du et al. 2022): the SAF teacher is an EMA
    copy of the model instead of a per-sample logit buffer. The KL term is active from epoch
    ``kl_start_epoch`` on (``epoch >= kl_start_epoch``, epochs counted from 0; see :class:`SAF`
    on the gate)."""

    def __init__(self, model, base_optimizer, reinforce=0.3, temperature=5.0,
                 ema_decay=0.999, kl_start_epoch=0, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.reinforce, self.T, self.decay, self.kl_start = reinforce, temperature, ema_decay, kl_start_epoch
        self.ema_model = copy.deepcopy(model).to(self.device).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def effective_hparams(self):
        return {"reinforce": self.reinforce, "temperature": self.T,
                "ema_decay": self.decay, "kl_start_epoch": self.kl_start}

    @torch.no_grad()
    def _update_ema(self):
        d = self.decay
        for ep, mp in zip(self.ema_model.parameters(), self.model.parameters()):
            ep.mul_(d).add_(mp, alpha=1.0 - d)
        # timm's ModelEmaV2 (the official MESA teacher) EMAs *all* state, including BatchNorm
        # running stats; integer buffers (num_batches_tracked) hold no statistics, so copy those.
        for eb, mb in zip(self.ema_model.buffers(), self.model.buffers()):
            if eb.dtype.is_floating_point:
                eb.mul_(d).add_(mb, alpha=1.0 - d)
            else:
                eb.copy_(mb)

    def step(self, x, y, loss_fn, idx=None):
        x, y = x.to(self.device), y.to(self.device)
        self.opt.zero_grad()
        logits = self.model(x)
        ce = loss_fn(logits, y)  # the clean task loss we report (comparable across methods)
        loss = ce
        if self.epoch >= self.kl_start:
            with torch.no_grad():
                teacher = self.ema_model(x)
            loss = ce + self.reinforce * _kl_trajectory(logits, teacher, self.T, self.kl_dtype)
        loss.backward()  # but we optimise the augmented objective
        self.opt.step()
        self._update_ema()
        # 2 forwards (student + EMA teacher) once the KL term is active, else 1; one backward.
        self._count_passes(2 if self.epoch >= self.kl_start else 1, 1, x.shape[0])
        return ce.item(), logits.detach()


SAM_METHODS = {
    "erm": ERM,
    "sam": SAM,
    "asam": ASAM,
    "looksam": LookSAM,
    "msam": MSAM,
    "saf": SAF,
    "mesa": MESA,
}


def method_hparams(name: str) -> list[str]:
    """The hyperparameters a sharpness method takes (its constructor arguments, including those
    of the classes it extends, minus the model, the optimizer and the run context)."""
    if name not in SAM_METHODS:
        raise KeyError(f"Unknown SAM method '{name}'. Available: {sorted(SAM_METHODS)}")
    names: list[str] = []
    for klass in SAM_METHODS[name].__mro__:
        if klass is SharpnessMethod or "__init__" not in vars(klass):
            continue
        for p in inspect.signature(klass.__init__).parameters.values():
            if (p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                    and p.name not in ("self", "model", "base_optimizer", *_CONTEXT)
                    and p.name not in names):
                names.append(p.name)
    return names


def check_hparams(name: str, hparams: dict) -> None:
    """Raise ``KeyError`` for an unknown method and ``ValueError`` for a hyperparameter it does
    not take, naming the ones it does."""
    accepted = method_hparams(name)
    unknown = sorted(set(hparams) - set(accepted))
    if unknown:
        takes = ", ".join(accepted) if accepted else "none"
        raise ValueError(f"sharpness method '{name}' does not take hyperparameter(s) {unknown}; "
                         f"it takes: {takes}")


def build_method(name: str, model, base_optimizer, **ctx) -> SharpnessMethod:
    """Build a sharpness method by registry name. ``ctx`` carries the run context (num_classes,
    num_train, device, kl_dtype) and the method's own hyperparameters (rho, k, ...); a
    hyperparameter the method does not take is an error."""
    check_hparams(name, {k: v for k, v in ctx.items() if k not in _CONTEXT})
    return SAM_METHODS[name](model, base_optimizer, **ctx)


def list_methods():
    return sorted(SAM_METHODS)


def effective_hparams(name: str, hparams: dict) -> dict:
    """``hparams`` as method ``name`` runs them, where that differs from what was requested: SAF
    starts its KL term at ``max(kl_start_epoch, lookback)``. Run records and indexes hold these
    effective values, so a selection read back from an index must be compared with them, not with
    the requested ones."""
    out = dict(hparams)
    if name == "saf" and ("kl_start_epoch" in out or "lookback" in out):
        defaults = inspect.signature(SAF.__init__).parameters
        start = out.get("kl_start_epoch", defaults["kl_start_epoch"].default)
        out["kl_start_epoch"] = max(start, out.get("lookback", defaults["lookback"].default))
    return out
