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

SAF and MESA are not perturbation methods: they add a KL trajectory-loss that penalises how
fast the network's outputs change, approximating sharpness for free.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SharpnessMethod", "SAM_METHODS", "build_method", "list_methods"]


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
                 device=None, **hparams):
        self.model = model
        self.opt = base_optimizer
        self.num_classes = num_classes
        self.num_train = num_train
        self.device = device or next(model.parameters()).device
        self.hparams = hparams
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


class SAM(SharpnessMethod):
    """Sharpness-Aware Minimisation (Foret et al. 2021). ``adaptive=True`` gives ASAM."""

    adaptive = False

    def __init__(self, model, base_optimizer, rho=0.05, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.rho = rho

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
        e = {}
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                e[p] = (p ** 2 if self.adaptive else 1.0) * p.grad * scale
                p.add_(e[p])
        # 2nd pass: gradient at the perturbed point (without touching BN stats).
        self.opt.zero_grad()
        _disable_running_stats(self.model)
        loss_fn(self.model(x), y).backward()
        _enable_running_stats(self.model)
        # descend back to w and take the sharpness-aware step.
        with torch.no_grad():
            for p, ep in e.items():
                p.sub_(ep)
        self.opt.step()
        self._count_passes(2, 2, x.shape[0])
        return loss.item(), logits.detach()


class ASAM(SAM):
    """Adaptive SAM (Kwon et al. 2021): scale-invariant perturbations; uses a larger rho."""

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
            e = {p: g_clean[p] * scale for p in g_clean}
            with torch.no_grad():
                for p, ep in e.items():
                    p.add_(ep)
            self.opt.zero_grad()
            _disable_running_stats(self.model)
            loss_fn(self.model(x), y).backward()  # p.grad becomes the perturbed gradient g_adv
            _enable_running_stats(self.model)
            with torch.no_grad():
                for p, ep in e.items():
                    p.sub_(ep)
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
    momentum buffer accumulates ``+grad``; matching the official implementation, the gradient is
    evaluated at ``w - rho * v/||v||`` (github.com/MarlonBecker/MSAM, verified directly against
    its own ``move_back_from_momentumAscent`` -- this is a lower-loss look-ahead point, *not* a
    SAM-style ascent)."""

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
        with torch.no_grad():
            e = [v * scale for v in self.v]
            for p, ep in zip(self.params, e):
                p.sub_(ep)                       # perturb to w - rho * v/||v|| (momentum direction)
        self.opt.zero_grad()
        logits = self.model(x)                   # one pass at the perturbed point, so the reported
        loss = loss_fn(logits, y)                # train loss/acc are at perturbed weights (1x cost)
        loss.backward()
        with torch.no_grad():
            for p, ep in zip(self.params, e):
                p.add_(ep)                       # restore to w
            for v, p in zip(self.v, self.params):
                if p.grad is not None:
                    v.mul_(self.momentum).add_(p.grad)
        self.opt.step()
        self._count_passes(1, 1, x.shape[0])
        return loss.item(), logits.detach()


def _kl_trajectory(logits, target_logits, temperature):
    """KL( softmax(target/T) || softmax(logits/T) ) * T^2 -- i.e. KL(teacher || student) with
    teacher = ``target_logits``, the direction used by the official SAF/MESA implementations.
    (``F.kl_div(log_softmax(student), softmax(teacher))`` evaluates exactly this.)"""
    t = temperature
    return F.kl_div(F.log_softmax(logits / t, dim=1),
                    F.softmax(target_logits / t, dim=1),
                    reduction="none").sum(1).mean() * (t ** 2)


class SAF(SharpnessMethod):
    """Sharpness-Aware training for Free (Du et al. 2022): penalise the KL divergence between
    the current outputs and the same samples' outputs from ``lookback`` epochs ago."""

    requires_index = True

    def __init__(self, model, base_optimizer, reinforce=0.16, temperature=2.0,
                 lookback=1, kl_start_epoch=1, **kw):
        # `reinforce` matches the official SAF; `lookback`/`kl_start_epoch`/`temperature` are
        # scaled down for this framework's short, few-class runs (the official 300-epoch ImageNet
        # values lookback=3, kl_start_epoch=5, temperature=5 would leave a short run with no KL).
        super().__init__(model, base_optimizer, **kw)
        assert self.num_train and self.num_classes, "SAF needs num_train and num_classes"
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
            loss = ce + self.reinforce * _kl_trajectory(logits, target, self.T)
        self.memory[idx, self.epoch % (self.E + 1)] = logits.detach()
        loss.backward()  # but we optimise the augmented objective
        self.opt.step()
        self._count_passes(1, 1, x.shape[0])
        return ce.item(), logits.detach()


class MESA(SharpnessMethod):
    """Memory-Efficient Sharpness-Aware training (Du et al. 2022): the SAF teacher is an EMA
    copy of the model instead of a per-sample logit buffer."""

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
            loss = ce + self.reinforce * _kl_trajectory(logits, teacher, self.T)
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


def build_method(name: str, model, base_optimizer, **ctx) -> SharpnessMethod:
    """Build a sharpness method by registry name. ``ctx`` carries num_classes / num_train /
    device and the method's own hyperparameters (rho, k, ...)."""
    if name not in SAM_METHODS:
        raise KeyError(f"Unknown SAM method '{name}'. Available: {sorted(SAM_METHODS)}")
    return SAM_METHODS[name](model, base_optimizer, **ctx)


def list_methods():
    return sorted(SAM_METHODS)
