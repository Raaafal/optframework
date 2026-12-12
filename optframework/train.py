"""Training loop, evaluation and structured result logging.

A :class:`Trainer` ties together a dataset, a tiny model, a base optimizer and a sharpness
method, runs a cosine-annealed training schedule and writes three artefacts per run:

  * ``<run_id>.json``  -- the full record: config, flat config, metadata, history, summary
  * ``<run_id>.jsonl`` -- one row per epoch (for plotting)
  * ``index.jsonl``    -- one flat row per run appended to a shared file (for aggregation)

Every file embeds the SAM variant and optimizer explicitly, so results are trivial to parse.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import platform
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from .config import ExperimentConfig
from .data import build_dataloaders
from .hardware import hardware_info, resource_usage
from .models import build_model, count_parameters
from .optimizers import build_optimizer, set_lr
from .sam import build_method


# Resolved optimizer hyperparameters worth flattening into the shared index (the full per-group
# set is always kept in metadata.effective_optimizer_hparams); this keeps the flat table readable.
_INDEXED_OPT_HPARAMS = {
    "lr", "betas", "eps", "weight_decay", "momentum", "nesterov", "dampening", "shampoo_beta",
    "precondition_frequency", "max_precond_dim", "precondition_1d", "normalize_grads",
    "merge_dims", "correct_bias",
}


def _effective_optimizer_hparams(optimizer) -> dict:
    """The hyperparameters actually in effect on the primary parameter group -- including values
    that came from the optimizer's own defaults rather than the user. For ``HybridOptimizer`` this
    is the first sub-optimizer's group (the KL/main optimizer)."""
    groups = optimizer.param_groups
    return {k: v for k, v in groups[0].items() if k != "params"} if groups else {}


def _global_vec_norm(vs):
    return torch.sqrt(sum((v * v).sum() for v in vs))


@contextlib.contextmanager
def _math_attention():
    """Force the math scaled-dot-product-attention kernel. The flash / memory-efficient kernels do
    not implement a second derivative, so Hessian-vector products through attention (e.g. the ViT)
    error out unless the math kernel is used. Version-robust, and a no-op if neither API exists."""
    cm = None
    try:  # PyTorch >= 2.2
        from torch.nn.attention import SDPBackend, sdpa_kernel
        cm = sdpa_kernel(SDPBackend.MATH)
    except Exception:
        try:  # PyTorch 2.0 / 2.1
            cm = torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_mem_efficient=False, enable_math=True)
        except Exception:
            cm = contextlib.nullcontext()
    with cm:
        yield


def hessian_eig_and_trace(loss_closure, params, power_iters=20, hutchinson_samples=10):
    """Dominant Hessian eigenvalue and trace of ``loss_closure()`` w.r.t. ``params`` via
    Hessian-vector products (no explicit Hessian is formed).

      * ``lambda_max`` -- power iteration, returned as the signed Rayleigh quotient ``vᵀHv`` (a
        negative-curvature direction reports a negative value), matching tools like PyHessian.
      * ``trace``      -- Hutchinson's estimator ``E[zᵀHz]`` with Rademacher ``z`` (exact for a
        diagonal Hessian, unbiased in general).

    Probe vectors are drawn from the global RNG, so a caller that must stay reproducible /
    non-perturbing should snapshot and restore the RNG around this call. Params are not updated and
    no gradients are left behind beyond transient autograd graphs.
    """
    def hvp(vec):
        with _math_attention():  # attention's flash/mem-efficient kernels lack a 2nd derivative
            loss = loss_closure()
            grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
            grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]
            dot = sum((g * v).sum() for g, v in zip(grads, vec))
            hv = torch.autograd.grad(dot, params, allow_unused=True)
        return [h if h is not None else torch.zeros_like(p) for h, p in zip(hv, params)]

    v = [torch.randn_like(p) for p in params]
    norm = _global_vec_norm(v)
    v = [vi / (norm + 1e-12) for vi in v]
    lambda_max = 0.0
    for _ in range(power_iters):
        hv = hvp(v)
        lambda_max = float(sum((h * vi).sum() for h, vi in zip(hv, v)))  # Rayleigh quotient (v unit)
        norm = _global_vec_norm(hv)
        if float(norm) < 1e-12:
            break
        v = [h / norm for h in hv]

    trace = 0.0
    for _ in range(hutchinson_samples):
        z = [torch.randint(0, 2, p.shape, device=p.device).to(p.dtype) * 2 - 1 for p in params]
        hz = hvp(z)
        trace += float(sum((h * zi).sum() for h, zi in zip(hz, z)))
    trace /= max(1, hutchinson_samples)
    return lambda_max, trace


def _measure_flops(model, loss_fn, x, y):
    """``(forward_flops, forward_backward_flops)`` for one batch via torch's ``FlopCounterMode``;
    ``(None, None)`` if it is unavailable or fails. Eval mode; leaves no gradients behind and does
    not update the weights. These are model FLOPs, the usual convention: in eval mode activation
    checkpointing (on for gpt2-large) does not run, so its recomputation, about one extra forward
    per step, is not counted in ``total_train_flops``."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None, None
    try:
        was_training = model.training
        model.eval()
        with FlopCounterMode(display=False) as fc:
            model(x)
        fwd = int(fc.get_total_flops())
        with FlopCounterMode(display=False) as fc2:
            loss_fn(model(x), y).backward()
        fwdbwd = int(fc2.get_total_flops())
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        return fwd, fwdbwd
    except Exception:
        model.zero_grad(set_to_none=True)
        return None, None


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(name: str) -> torch.device:
    """The torch device for ``name``. A CUDA device without CUDA is an error rather than a silent
    fall back to the CPU, which would run the experiment on another device than the one its
    config (and resume) records."""
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device '{name}' was requested but CUDA is not available; pass "
                           f"--device cpu to run on the CPU")
    return torch.device(name)


def _set_deterministic(on: bool):
    """Deterministic algorithms and cuDNN flags (``ExperimentConfig.deterministic``). Must run
    before the first CUDA kernel: cuBLAS reads ``CUBLAS_WORKSPACE_CONFIG`` when it starts. Slower,
    and an operation without a deterministic implementation then raises instead of running."""
    if not on:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _lock_file(f, acquire: bool):
    """Acquire/release an exclusive OS lock on byte 0 of ``f`` (cross-process and cross-thread).
    Auto-released when the file closes, so there is never a stale lock to clean up."""
    try:
        import fcntl  # POSIX
        fcntl.flock(f.fileno(), fcntl.LOCK_EX if acquire else fcntl.LOCK_UN)
    except ImportError:
        import msvcrt  # Windows
        f.seek(0)
        if acquire:
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    return
                except OSError:
                    time.sleep(0.01)
        else:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass


def _append_line_atomically(path: str, line: str):
    """Append one line to a shared file, serialised by an OS lock so concurrent sweep workers
    never interleave or drop rows.

    If the file does not end in a newline (a writer killed mid-line), a newline is written first:
    the torn line stays one unparseable line, and the new row stays a healthy line of its own
    instead of being glued onto it."""
    data = line.encode("utf-8")
    with open(path, "a+b") as f:
        _lock_file(f, True)
        try:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    data = b"\n" + data
                f.seek(0, os.SEEK_END)
            f.write(data)
            f.flush()
        finally:
            _lock_file(f, False)


_CODE_VERSION = None


def code_version() -> dict:
    """The code a run executed: the git commit of the checkout (and whether the package has
    uncommitted changes), plus a SHA-256 over the package's Python sources (including a fetched
    ``_kl.py``), which identifies the code even without git. Computed once per process."""
    global _CODE_VERSION
    if _CODE_VERSION is None:
        import hashlib
        import subprocess

        pkg = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for name in sorted(os.listdir(pkg)):
            if name.endswith(".py"):
                h.update(name.encode() + b"\0")
                with open(os.path.join(pkg, name), "rb") as f:
                    h.update(f.read())
                h.update(b"\0")
        commit = dirty = None
        try:
            commit = subprocess.run(["git", "-C", pkg, "rev-parse", "HEAD"], capture_output=True,
                                    text=True, timeout=10).stdout.strip() or None
            if commit:
                dirty = bool(subprocess.run(
                    ["git", "-C", pkg, "status", "--porcelain", "--", "."], capture_output=True,
                    text=True, timeout=10).stdout.strip())
        except Exception:  # no git, or not a checkout: the source digest still identifies the code
            commit = dirty = None
        _CODE_VERSION = {"git_commit": commit, "git_dirty": dirty,
                         "source_sha256": h.hexdigest()}
    return dict(_CODE_VERSION)


def _ppl(loss: float) -> float:
    """Perplexity = exp(cross-entropy). A loss above 20 nats is clamped there (exp(20), about
    4.9e8), so a very large but finite loss logs a large finite perplexity instead of
    overflowing. A NaN loss (a diverged run) stays NaN: the analysis treats a non-finite metric as
    a diverged seed and leaves it out of every mean (``n_seeds`` counts the rest)."""
    return float(math.exp(min(float(loss), 20.0)))


class _Diverged(Exception):
    """Training cannot continue: a training loss was not finite, or a step failed numerically
    (:meth:`Trainer._step`). ``seconds`` is the training time of the epoch so far."""

    seconds = 0.0


def _is_linalg_error(error: BaseException) -> bool:
    """Is ``error`` a failed matrix decomposition (``torch.linalg.LinAlgError``)? The
    preconditioned optimizers decompose their gradient statistics; a statistic that has become
    ill-conditioned makes the decomposition fail while everything is still finite."""
    return isinstance(error, getattr(torch.linalg, "LinAlgError", ()))


def _all_finite(obj) -> bool:
    """Whether every floating-point tensor in ``obj`` (a tensor, or dicts and sequences of them,
    nested) is finite. Anything else in it is ignored."""
    if torch.is_tensor(obj):
        if not (obj.is_floating_point() or obj.is_complex()):
            return True
        return bool(torch.isfinite(obj).all())
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


class _LMLoss(nn.Module):
    """Next-token cross-entropy for the LM path.

    The model already returns flattened ``(B*T, vocab)`` logits; this flattens the ``(B, T)``
    targets to match, so SAM/MESA and the trainer call it with the exact same ``loss_fn(logits, y)``
    signature as the classification :class:`~torch.nn.CrossEntropyLoss`.

    On CUDA the GPT forward runs under bfloat16 autocast and returns bfloat16 logits; by default
    the cross-entropy is computed from them as they are (the published runs did this: their losses
    and perplexities sit on a bfloat16 grid, ``study_limitations.md`` section 2.8). ``fp32=True``
    (``ExperimentConfig.fp32_lm_loss``) casts the logits to float32 first.
    """

    def __init__(self, label_smoothing: float = 0.0, fp32: bool = False):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.fp32 = fp32

    def forward(self, logits, y):
        return self.ce(logits.float() if self.fp32 else logits, y.reshape(-1))


class Trainer:
    def __init__(self, config: ExperimentConfig):
        if config.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {config.epochs}")
        self.cfg = config
        _set_deterministic(config.deterministic)
        _seed_everything(config.seed)
        self.device = _resolve_device(config.device)

        # Language modeling caps the per-GPU batch to a memory-safe size for the model scale (one
        # configured batch can't both fill a 124M and fit a 774M on a single GPU); vision is
        # unaffected. The `llm-h100-quick` trial run confirms the caps.
        from .text_data import is_lm_dataset
        _bs, _vbs = config.batch_size, config.val_batch_size
        if is_lm_dataset(config.dataset):
            from .gpt import lm_max_batch
            _cap = lm_max_batch(config.model, config.batch_size)
            _bs, _vbs = min(_bs, _cap), min(_vbs, _cap)
        self.train_loader, self.val_loader, self.test_loader, self.spec = build_dataloaders(
            config.dataset, batch_size=_bs, data_root=config.data_root,
            augment=config.augment, download=config.download, num_workers=config.num_workers,
            val_batch_size=_vbs, seed=config.seed, val_fraction=config.val_fraction,
            block_size=config.block_size, max_train_blocks=config.max_train_blocks,
            max_eval_blocks=config.max_eval_blocks,
        )
        # The batch sizes actually used (post-cap). config records the *configured* values; these
        # are written to metadata and the index so the per-scale record is honest.
        self._eff_bs, self._eff_vbs = _bs, _vbs
        if len(self.train_loader) == 0:
            raise ValueError(
                f"the training split yields no batch: {len(self.train_loader.dataset)} training "
                f"example(s) at batch size {_bs} (language-model training drops an incomplete "
                f"last batch); use a smaller batch size or more training data")
        if (config.val_fraction == 0 and self.spec.task != "lm" and config.dataset != "synthetic"):
            print(f"[train] WARNING: val_fraction=0 holds out no validation split, so the epoch "
                  f"is selected on the {config.dataset} test split and the reported test "
                  f"accuracy is optimistic (the setting is recorded with the run)", flush=True)
        # Build the model and loss for the task. Language modeling uses a GPT-2 LM whose forward
        # returns flattened (B*T, vocab) logits, so the optimizer/SAM/metric machinery below is
        # shared verbatim with the vision path; the LM loss flattens the (B, T) targets to match.
        if self.spec.task == "lm":
            from .gpt import build_lm_model
            if config.sam == "saf":
                raise ValueError(
                    "SAF stores a per-example full-vocab logit buffer (num_blocks x vocab), "
                    "infeasible at LM vocabulary size; use MESA (EMA-teacher) for an LM run.")
            self.model = build_lm_model(
                config.model, vocab_size=self.spec.num_classes, block_size=self.spec.block_size,
                pretrained=config.pretrained, use_compile=config.use_compile).to(self.device)
            self.loss_fn = _LMLoss(label_smoothing=config.label_smoothing,
                                   fp32=config.fp32_lm_loss)
            # Validation and test report the plain cross-entropy (perplexity is exp of it), not
            # the label-smoothed training objective.
            self.eval_loss_fn = _LMLoss(fp32=config.fp32_lm_loss)
        else:
            self.model = build_model(config.model, self.spec.in_channels, self.spec.num_classes,
                                     self.spec.image_size).to(self.device)
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
            self.eval_loss_fn = nn.CrossEntropyLoss()
        self.optimizer = build_optimizer(config.optimizer, self.model.parameters(),
                                         **config.optimizer_hparams)
        self.base_lr = self.optimizer.param_groups[0]["lr"]
        self.method = build_method(
            config.sam, self.model, self.optimizer,
            num_classes=self.spec.num_classes, num_train=len(self.train_loader.dataset),
            device=self.device, kl_dtype=torch.float32 if config.fp32_lm_loss else None,
            **config.sam_hparams,
        )
        # Resolved hyperparameters (incl. builder defaults the user never typed), captured for the
        # record so every result file fully documents the optimizer and SAM settings used. Taken
        # here, before training, so the learning rate recorded is the configured one rather than
        # the end of the decayed schedule.
        self._eff_opt = _effective_optimizer_hparams(self.optimizer)
        self._eff_groups = [copy.deepcopy({k: v for k, v in g.items() if k != "params"})
                            for g in self.optimizer.param_groups]
        # How many tensors and weights each parameter group holds: for a hybrid optimizer, how
        # much of the model the KL optimizer preconditions and how much its AdamW fallback takes.
        self._group_sizes = [{"tensors": len(g["params"]),
                              "parameters": int(sum(p.numel() for p in g["params"]))}
                             for g in self.optimizer.param_groups]
        self._eff_sam = self.method.effective_hparams()
        self._steps_done = 0
        # A fixed batch (from the shuffle-free, clean validation loader), used for the optional
        # sharpness probes and the one-off FLOPs measurement. Both the fetch and the FLOPs
        # measurement run inside one RNG save/restore, so neither perturbs the training RNG stream:
        # the trained model is bit-for-bit identical whether or not probes/FLOPs are measured, and
        # across torch builds where FlopCounterMode is or isn't available. (Forward is currently
        # deterministic; the guard keeps this robust to any future stochastic layer, e.g. dropout.)
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        _, px, py = next(iter(self.val_loader))
        self._probe_x, self._probe_y = px.to(self.device), py.to(self.device)
        # Model compute scale, measured once: per-batch forward and forward+backward FLOPs.
        self._flops_fwd, self._flops_fwdbwd = _measure_flops(
            self.model, self.loss_fn, self._probe_x, self._probe_y)
        self._probe_bs = int(self._probe_x.shape[0])
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

    # -- learning-rate schedule: linear warmup then cosine decay to min_lr --
    def _lr_at(self, epoch: int) -> float:
        """The learning rate for a whole epoch: linear warmup, then cosine decay towards
        ``min_lr``. It is set once per epoch from ``(epoch - warmup) / (epochs - warmup)``, as
        ``CosineAnnealingLR(T_max=epochs)`` stepped per epoch, so the last epoch still runs above
        ``min_lr`` (at 14.6% of the base rate in a four-epoch run without warmup), the same for
        every method."""
        c = self.cfg
        if c.warmup_epochs > 0 and epoch < c.warmup_epochs:
            return self.base_lr * (epoch + 1) / c.warmup_epochs
        progress = (epoch - c.warmup_epochs) / max(1, c.epochs - c.warmup_epochs)
        return c.min_lr + 0.5 * (self.base_lr - c.min_lr) * (1 + math.cos(math.pi * progress))

    def _state_is_finite(self) -> bool:
        """Whether every weight and every gradient is finite."""
        return all(bool(torch.isfinite(t).all()) for p in self.model.parameters()
                   for t in (p, p.grad) if t is not None)

    def _optimizer_state_is_finite(self) -> bool:
        """Whether every tensor the optimizer keeps (momenta, gradient statistics,
        preconditioners) is finite."""
        return _all_finite(self.optimizer.state_dict())

    def _numerical_failure(self, error: BaseException):
        """What made a training step raise ``error``, if it is the numbers of this run: lost
        weights or gradients, lost optimizer statistics, or a failed matrix decomposition. ``None``
        for any other error (out of memory, a failed device, a bug)."""
        if not self._state_is_finite():
            return "a training step failed with non-finite weights or gradients"
        if not self._optimizer_state_is_finite():
            return "a training step failed with non-finite optimizer statistics"
        if _is_linalg_error(error):
            return "a matrix decomposition in the optimizer failed"
        return None

    def _step(self, x, y, idx):
        """One training step, ``(loss, logits)``. A non-finite loss ends the run
        (:class:`_Diverged`): the gradient of such a loss is not finite either, so the weights are
        lost with the step that follows it at the latest. A step that raises while the weights,
        the gradients or the optimizer's statistics are not finite, or whose error is a failed
        matrix decomposition in the optimizer (:func:`_is_linalg_error`), ends the run the same
        way: these are what this configuration computes, and a rerun would fail again. Any other
        error is raised as it is."""
        try:
            loss, logits = self.method.step(x, y, self.loss_fn, idx)
        except Exception as e:
            try:
                what = self._numerical_failure(e)
            except Exception:          # the state cannot be read (a failed device): ``e`` stands
                what = None
            if what is None:
                raise
            raise _Diverged(f"{what} ({type(e).__name__}: {e})") from e
        self._steps_done += 1
        if not math.isfinite(loss):
            raise _Diverged("the training loss is not finite")
        return loss, logits

    def _train_epoch(self, epoch: int):
        """One pass over the training split: ``(mean loss, accuracy, seconds, examples, tokens)``.
        Loss and accuracy are averaged per target (per token for a language model); ``examples``
        counts sequences or images, ``tokens`` the targets. Raises :class:`_Diverged` at the first
        step whose loss is not finite."""
        self.method.set_epoch(epoch)
        self.model.train()
        loss_sum = correct = total = examples = 0
        t0 = time.time()
        try:
            for idx, x, y in self.train_loader:
                loss, logits = self._step(x, y, idx)
                n = y.numel()
                loss_sum += loss * n
                correct += (logits.argmax(1).cpu() == y.reshape(-1)).sum().item()
                total += n
                examples += int(y.shape[0])
        except _Diverged as e:
            e.seconds = time.time() - t0
            raise
        if total == 0:
            raise ValueError("the training split yielded no batch")
        # Pure training time (forward/backward/step only), excluding the evaluation passes below.
        return loss_sum / total, correct / total, time.time() - t0, examples, total

    @torch.no_grad()
    def _evaluate(self, loader):
        self.model.eval()
        loss_sum = correct = total = 0
        for idx, x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            n = y.numel()
            loss_sum += self.eval_loss_fn(logits, y).item() * n
            correct += (logits.argmax(1) == y.reshape(-1)).sum().item()
            total += n
        return loss_sum / total, correct / total

    def _sharpness_probe(self, rho: float = 0.05):
        """A method-agnostic sharpness proxy on the fixed probe batch (eval mode), comparable
        across optimizers and SAM variants: the gradient L2-norm at the current weights, and the
        rise in loss after one SAM-style ascent of radius ``rho`` along the normalised gradient.
        The radius is fixed (0.05) for every run, whatever a SAM variant's own ``rho``, so the
        probe measures all runs the same way. Weights are perturbed then restored exactly, so
        this never affects training. (On the language path the loss is computed from bfloat16
        logits unless ``fp32_lm_loss`` is set, so the loss rise comes in bfloat16 steps.)"""
        self.model.eval()
        x, y = self._probe_x, self._probe_y
        self.optimizer.zero_grad()
        loss = self.loss_fn(self.model(x), y)
        loss.backward()
        params = [p for p in self.model.parameters() if p.grad is not None]
        grad_norm = (torch.norm(torch.stack([p.grad.norm(2) for p in params]), 2)
                     if params else torch.zeros((), device=self.device))
        scale = float(rho / (grad_norm + 1e-12))
        with torch.no_grad():
            backup = [p.detach().clone() for p in params]  # exact restore (add_/sub_ is not bit-exact)
            for p in params:
                p.add_(p.grad, alpha=scale)          # ascend to w + rho * g/||g||
            loss_pert = self.loss_fn(self.model(x), y)
            for p, b in zip(params, backup):
                p.copy_(b)                           # restore weights bit-for-bit
        self.optimizer.zero_grad()
        return float(grad_norm), float((loss_pert - loss).detach())

    def _hessian_sharpness(self):
        """Dominant Hessian eigenvalue (`lambda_max`) and trace of the loss at the current weights,
        on the fixed probe batch (eval mode), via Hessian-vector products. RNG- and weight-neutral:
        the random probe vectors are drawn under a saved/restored RNG and no step is taken."""
        self.model.eval()
        x, y = self._probe_x, self._probe_y
        params = [p for p in self.model.parameters() if p.requires_grad]
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        lam, tr = hessian_eig_and_trace(lambda: self.loss_fn(self.model(x), y), params)
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        self.optimizer.zero_grad()
        return lam, tr

    def fit(self) -> dict:
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        epoch_path = os.path.join(self.cfg.out_dir, self.cfg.run_id() + ".jsonl")
        history = []
        best = {"val_acc": -1.0, "epoch": -1, "test_acc": 0.0,
                "val_loss": float("inf"), "test_loss": float("inf")}
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)  # peak GPU memory for this run
        start = time.time()
        train_seconds_total = 0.0
        diverged = None
        with open(epoch_path, "w") as epoch_file:
            for epoch in range(self.cfg.epochs):
                set_lr(self.optimizer, self._lr_at(epoch))
                t0 = time.time()
                try:
                    tr_loss, tr_acc, train_seconds, n_seen, n_targets = self._train_epoch(epoch)
                except _Diverged as e:
                    # The run ends here and is recorded as diverged: it has no result, and its
                    # remaining epochs would compute nothing but NaN.
                    train_seconds_total += e.seconds
                    diverged = {"epoch": epoch, "reason": str(e)}
                    print(f"[train] {self.cfg.run_id()} diverged in epoch {epoch}: {e}",
                          flush=True)
                    break
                train_seconds_total += train_seconds
                va_loss, va_acc = self._evaluate(self.val_loader)
                te_loss, te_acc = self._evaluate(self.test_loader)
                # Non-finite logits still have an argmax, so an accuracy computed from them is a
                # number without meaning (near chance); a non-finite loss marks it as missing.
                if not math.isfinite(va_loss):
                    va_acc = float("nan")
                if not math.isfinite(te_loss):
                    te_acc = float("nan")
                row = {
                    "epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"],
                    "train_loss": tr_loss, "train_acc": tr_acc,
                    "val_loss": va_loss, "val_acc": va_acc,
                    "test_loss": te_loss, "test_acc": te_acc,
                    "train_seconds": train_seconds,  # training only, no eval
                    # Examples (images or sequences) per second; a language model also logs its
                    # tokens per second. (Language records written before tokens_per_sec existed
                    # logged tokens per second under samples_per_sec.)
                    "samples_per_sec": (n_seen / train_seconds) if train_seconds > 0 else 0.0,
                    # train + both eval passes; the optional probes below are deliberately excluded
                    # so per-epoch timing stays comparable regardless of probe settings.
                    "seconds": time.time() - t0,
                }
                if self.spec.task == "lm":  # report perplexity alongside next-token accuracy
                    row["tokens_per_sec"] = (n_targets / train_seconds) if train_seconds > 0 else 0.0
                    row["train_ppl"], row["val_ppl"], row["test_ppl"] = (
                        _ppl(tr_loss), _ppl(va_loss), _ppl(te_loss))
                if self.cfg.log_sharpness:
                    row["grad_norm"], row["sharpness"] = self._sharpness_probe()
                if self.cfg.hessian_sharpness:
                    row["hessian_lambda_max"], row["hessian_trace"] = self._hessian_sharpness()
                history.append(row)
                epoch_file.write(json.dumps(row) + "\n")
                epoch_file.flush()
                # Model selection uses the held-out validation split; the test split is reported,
                # never selected on. (With val_fraction=0, validation aliases test.)
                if va_acc > best["val_acc"]:
                    best = {"val_acc": va_acc, "epoch": epoch, "test_acc": te_acc,
                            "val_loss": va_loss, "test_loss": te_loss}

        nan = float("nan")
        last = history[-1] if history else {}
        if diverged is None and history and best["epoch"] < 0:
            # Trained to the end without one finite validation loss: no result either.
            diverged = {"epoch": history[-1]["epoch"],
                        "reason": "no epoch had a finite validation loss"}
            print(f"[train] {self.cfg.run_id()} has no result: {diverged['reason']}", flush=True)
        # A run has a result when it trained to the end and some epoch had a finite validation
        # loss. A diverged run has none: its metrics are NaN, which the analysis leaves out of
        # every mean and counts (``n_runs`` against ``n_seeds``), and what it reached before
        # diverging is kept apart in the *_before_divergence fields.
        has_result = diverged is None and best["epoch"] >= 0
        if not has_result:
            before, best = best, {"val_acc": nan, "epoch": -1, "test_acc": nan,
                                  "val_loss": nan, "test_loss": nan}
        summary = {
            "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
            "test_acc_at_best_val": best["test_acc"],  # the headline number to report
            "final_train_loss": last.get("train_loss", nan),
            "final_train_acc": last.get("train_acc", nan),
            "final_val_acc": last.get("val_acc", nan),
            "final_test_acc": last.get("test_acc", nan),
            "diverged": diverged is not None,
            "epochs_completed": len(history),
            "total_seconds": time.time() - start,
            "total_train_seconds": train_seconds_total,  # summed training time, excluding eval
            "num_parameters": count_parameters(self.model),
            # The effective peak/base learning rate (read from the built optimizer), so the LR is
            # always a first-class field in the summary and index even when it comes from an
            # optimizer's default rather than an explicit --lr; the per-epoch schedule is in history.
            "base_lr": self.base_lr,
        }
        if diverged is not None:
            summary["diverged_epoch"] = diverged["epoch"]
            summary["divergence"] = diverged["reason"]
            if before["epoch"] >= 0:
                summary["best_epoch_before_divergence"] = before["epoch"]
                summary["best_val_acc_before_divergence"] = before["val_acc"]
                summary["test_acc_before_divergence"] = before["test_acc"]
        if self.spec.task == "lm":  # perplexity is the headline LM metric (exp of the CE loss)
            summary["val_ppl_at_best_val"] = _ppl(best["val_loss"])
            summary["test_ppl_at_best_val"] = _ppl(best["test_loss"])
            summary["final_val_ppl"] = _ppl(last.get("val_loss", nan))
            summary["final_test_ppl"] = _ppl(last.get("test_loss", nan))
        if self.cfg.log_sharpness and history and "sharpness" in history[-1]:
            # Headline sharpness for the index, so it can be aggregated across runs (the full
            # per-epoch sharpness/grad-norm curve lives in history).
            summary["final_sharpness"] = history[-1]["sharpness"]
            summary["final_grad_norm"] = history[-1]["grad_norm"]
        if self.cfg.hessian_sharpness and history and "hessian_lambda_max" in history[-1]:
            summary["final_hessian_lambda_max"] = history[-1]["hessian_lambda_max"]
            summary["final_hessian_trace"] = history[-1]["hessian_trace"]
        # Empirical compute accounting: the method's true cost (passes vs. ERM's 1F/1B) and, when
        # FLOPs are measurable, the total training FLOPs.
        steps = (len(self.train_loader) * self.cfg.epochs if diverged is None
                 else self._steps_done)
        m = self.method
        counted = m.n_forward > 0 or not steps
        if not counted:
            # A method that never calls _count_passes (a custom one following an old snippet)
            # would otherwise be recorded as free: zero passes and zero FLOPs.
            warnings.warn(f"sharpness method '{self.cfg.sam}' counted no passes, so the run "
                          "records no pass counts or FLOPs; call self._count_passes(n_forward, "
                          "n_backward, batch_size) in its step()", stacklevel=2)
        else:
            summary["forward_passes"] = m.n_forward
            summary["backward_passes"] = m.n_backward
            summary["forward_passes_per_step"] = m.n_forward / steps if steps else 0.0
            summary["backward_passes_per_step"] = m.n_backward / steps if steps else 0.0
        if self._flops_fwd is not None and counted:
            ps_fwd = self._flops_fwd / self._probe_bs
            ps_fwdbwd = self._flops_fwdbwd / self._probe_bs
            # Back-propagated sample-passes cost a full forward+backward; any forward-only passes
            # (e.g. MESA's EMA teacher) cost one forward each.
            summary["total_train_flops"] = (ps_fwdbwd * m.backward_samples
                                            + ps_fwd * (m.forward_samples - m.backward_samples))
        from . import __version__
        metadata = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "framework_version": __version__,
            "code_version": code_version(),
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "device": str(self.device),
            "num_parameters": count_parameters(self.model),
            "dataset_spec": dataclasses.asdict(self.spec),
            "dataset_sizes": {
                "train": len(self.train_loader.dataset),
                "val": len(self.val_loader.dataset),
                "test": len(self.test_loader.dataset),
            },
            # Fully resolved settings actually in effect (defaults included), so a result file is
            # self-documenting without the source: optimizer group hyperparameters and SAM hparams.
            "effective_optimizer_hparams": self._eff_opt,
            # Every parameter group, so hybrid optimizers (KL + AdamW fallback) are fully
            # documented -- the primary group above does not cover the fallback's defaults.
            # Captured at construction: the configured learning rate, not the decayed one.
            "effective_optimizer_param_groups": self._eff_groups,
            # Tensors and weights per parameter group, in the same order.
            "optimizer_param_group_sizes": self._group_sizes,
            "effective_sam_hparams": self._eff_sam,
            "effective_batch_size": self._eff_bs,
            "effective_val_batch_size": self._eff_vbs,
            "flops_per_sample_forward": (self._flops_fwd / self._probe_bs) if self._flops_fwd else None,
            "flops_per_sample_forward_backward": (
                self._flops_fwdbwd / self._probe_bs) if self._flops_fwdbwd else None,
            "hardware": hardware_info(),
            "resource_usage": resource_usage(self.device),
            "library_versions": _library_versions(),
            "data_provenance": self._data_provenance(),
            "model_provenance": (getattr(self.model, "provenance", None)
                                 or getattr(getattr(self.model, "_orig_mod", None), "provenance",
                                            None)),
        }
        results = {
            "config": self.cfg.to_dict(),
            "config_flat": self.cfg.flat_dict(),
            "metadata": metadata,
            "history": history,
            "summary": summary,
        }
        self._write_results(results)
        return results

    def _data_provenance(self):
        """For a downloaded language corpus, its manifest (token counts and SHA-256 per split,
        and how it was built); ``None`` otherwise (the image datasets are versioned and
        checksum-verified by torchvision)."""
        from .text_data import LM_DATASETS, corpus_manifest

        spec = LM_DATASETS.get(self.cfg.dataset)
        if not spec or spec["hf"] is None:
            return None
        try:
            return corpus_manifest(self.cfg.dataset, self.cfg.data_root)
        except Exception as e:  # provenance must never fail a finished run
            return {"error": f"{type(e).__name__}: {e}"}

    def _write_results(self, results: dict):
        out = self.cfg.out_dir
        # Write the per-run record atomically (temp + rename) so a process killed mid-write never
        # leaves a half-written .json; a run is only ever observed complete-or-absent. The shared
        # index.jsonl row (appended under an OS lock below) is the authoritative completion marker
        # the resume logic checks, and it is written last.
        json_path = os.path.join(out, self.cfg.run_id() + ".json")
        tmp = json_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())  # rename-before-data on power loss would leave an empty .json
        os.replace(tmp, json_path)
        # One flat row per run, appended to a shared index for easy aggregation. A few headline
        # hardware/usage fields are flattened in alongside the settings and metrics.
        md = results["metadata"]
        hw = md["hardware"]
        usage = md["resource_usage"]
        gpu_name = (hw.get("gpu") or [{}])[0].get("name")
        # Resolved hyperparameters flattened as optimizer.*/sam.* so even defaulted values are
        # greppable. They overlay the configured values (flat_dict) and win on any overlap, so a
        # row records what the run used: SAF, for one, never starts its KL term before `lookback`
        # epochs exist, whatever `kl_start_epoch` was requested.
        eff_opt = {f"optimizer.{k}": v for k, v in md["effective_optimizer_hparams"].items()
                   if k in _INDEXED_OPT_HPARAMS}
        eff_sam = {f"sam.{k}": v for k, v in md["effective_sam_hparams"].items()}
        # A hybrid optimizer's last group is its AdamW fallback (KL optimizers route 1D and 4D
        # parameters there); its settings get fallback.* columns, outside the optimizer.*
        # hyperparameter columns the analysis groups by.
        groups = md["effective_optimizer_param_groups"]
        fallback = ({f"fallback.{k}": v for k, v in groups[-1].items() if k in _INDEXED_OPT_HPARAMS}
                    if self.cfg.optimizer.startswith("kl-") and len(groups) > 1 else {})
        index_row = {
            "run_id": self.cfg.run_id(),
            **self.cfg.flat_dict(),
            **eff_opt, **eff_sam, **fallback,
            # The post-cap batch sizes actually trained with (LM caps per model scale); the
            # flat_dict above records the configured value, which can be larger.
            "effective_batch_size": md["effective_batch_size"],
            "effective_val_batch_size": md["effective_val_batch_size"],
            **results["summary"],
            "device": md["device"],
            "gpu_name": gpu_name,
            "cpu_model": hw.get("cpu", {}).get("model"),
            "flops_per_sample_forward": md.get("flops_per_sample_forward"),
            **{k: usage[k] for k in (
                "process_rss_gb", "process_peak_rss_gb", "system_memory_used_gb",
                "gpu_peak_mem_allocated_gb", "gpu_peak_mem_reserved_gb",
                "gpu_mem_used_gb") if k in usage},
            "timestamp": md["timestamp"],
            "code_version": _short_code_version(md["code_version"]),
        }
        _append_line_atomically(os.path.join(out, "index.jsonl"),
                                json.dumps(index_row, default=str) + "\n")


def _library_versions() -> dict:
    """Versions of the libraries a run's numbers can depend on (those that are installed)."""
    import importlib.metadata as md

    out = {}
    for name in ("numpy", "scipy", "pandas", "torchvision", "transformers", "datasets", "tiktoken",
                 "matplotlib", "psutil"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            continue
    return out


def _short_code_version(cv: dict) -> str:
    """``<commit[:12]>`` (``+dirty`` with uncommitted package changes), or ``src:<digest[:12]>``
    without git -- the index column naming the code a run executed."""
    if cv.get("git_commit"):
        return cv["git_commit"][:12] + ("+dirty" if cv.get("git_dirty") else "")
    return "src:" + cv["source_sha256"][:12]


def run_experiment(config: ExperimentConfig) -> dict:
    """Run a single experiment to completion and return its results dict."""
    return Trainer(config).fit()
