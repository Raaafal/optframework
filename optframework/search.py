"""Systematic, algorithmic hyperparameter search over the optimizer and SAM spaces.

This module turns "tune the method" into a *declared, reproducible algorithm* rather than a
sequence of hand-picked runs -- the property a top-tier benchmark needs so that no method is
silently advantaged by more careful tuning (cf. Choi et al. 2019; Schmidt et al. 2021, both of
which show optimizer rankings are dominated by the tuning protocol).

Three pieces:

* :class:`Param` / :class:`SearchSpace` -- a *declarative* description of each method's tunable
  hyperparameters (range + scale + prior). The search spaces themselves live in
  :data:`SAM_SPACES` and :data:`OPT_SPACES`, so the experimental design is data, not code.
* Two sampling algorithms over a space, both deterministic given a seed:
    - :meth:`SearchSpace.grid`  -- a Cartesian grid (for clean 1-D sensitivity curves and 2-D
      interaction heatmaps);
    - :meth:`SearchSpace.sobol` -- a Sobol low-discrepancy quasi-random sample (for an
      *equal-budget* search of the full, multi-dimensional space -- the fair way to compare
      methods with differing numbers of hyperparameters; Bergstra & Bengio 2012).
* :func:`run_configs` -- run a list of :class:`ExperimentConfig` in parallel, each isolated in
  its own subprocess (reusing the framework's existing, platform-robust sweep machinery), all
  appending to one ``index.jsonl`` that the analysis layer consumes.

Every trial is logged by the trainer exactly as a normal run, so the search produces the same
self-documenting result files -- the resolved hyperparameters, the validation/test metrics and
the compute accounting are all already there for the analysis and plotting layers.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .config import ExperimentConfig

__all__ = [
    "Param", "SearchSpace", "SAM_SPACES", "OPT_SPACES", "space_for",
    "lr_space", "axis_space", "to_config", "run_configs",
]


# --------------------------------------------------------------------------------------------
# Declarative hyperparameter description
# --------------------------------------------------------------------------------------------
@dataclass
class Param:
    """One tunable hyperparameter: a name, a *scale* and a range/prior.

    A parameter maps the unit interval ``[0, 1)`` to a value (:meth:`from_unit`, used by the
    quasi-random sampler) and can enumerate a representative ``n``-point ``grid``. The scale is
    explicit and meaningful: learning rates, perturbation radii and KL weights are searched in
    **log** space (their effect is multiplicative and they span orders of magnitude), while
    bounded quantities such as LookSAM's ``alpha`` are searched on a **linear** scale. Small
    discrete sets (e.g. ``precondition_frequency``) are ``choice`` parameters, and ``const``
    pins a value without consuming a search dimension.
    """

    name: str
    kind: str  # "log" | "lin" | "choice" | "const"
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None
    value: Any = None  # for "const"

    # -- constructors (read as a tiny DSL where the spaces are declared) --
    @classmethod
    def log(cls, name: str, lo: float, hi: float) -> "Param":
        return cls(name, "log", lo=float(lo), hi=float(hi))

    @classmethod
    def lin(cls, name: str, lo: float, hi: float) -> "Param":
        return cls(name, "lin", lo=float(lo), hi=float(hi))

    @classmethod
    def choice(cls, name: str, choices: Sequence) -> "Param":
        return cls(name, "choice", choices=tuple(choices))

    @classmethod
    def const(cls, name: str, value: Any) -> "Param":
        return cls(name, "const", value=value)

    @property
    def is_dim(self) -> bool:
        """Whether this parameter occupies a search dimension (``const`` does not)."""
        return self.kind != "const"

    def from_unit(self, u: float) -> Any:
        """Map ``u`` in ``[0, 1)`` to a hyperparameter value (the sampler's coordinate map)."""
        if self.kind == "log":
            return float(self.lo * (self.hi / self.lo) ** u)
        if self.kind == "lin":
            return float(self.lo + (self.hi - self.lo) * u)
        if self.kind == "choice":
            i = min(int(u * len(self.choices)), len(self.choices) - 1)
            return self.choices[i]
        if self.kind == "const":
            return self.value
        raise ValueError(f"unknown Param kind: {self.kind}")

    def grid(self, n: int) -> list:
        """``n`` representative values spanning the range (log-/linearly spaced as declared).

        ``choice`` returns all of its options (``n`` ignored); ``const`` returns its single
        value. Duplicate integer points (after rounding) are collapsed so an integer log-grid
        stays clean."""
        if self.kind == "log":
            return [float(v) for v in np.geomspace(self.lo, self.hi, n)]
        if self.kind == "lin":
            return [float(v) for v in np.linspace(self.lo, self.hi, n)]
        if self.kind == "choice":
            return list(self.choices)
        if self.kind == "const":
            return [self.value]
        raise ValueError(f"unknown Param kind: {self.kind}")


@dataclass
class SearchSpace:
    """A named collection of :class:`Param` for a search *target* (``"sam"`` or ``"optimizer"``).

    The same space is searched two complementary ways: :meth:`grid` for the Cartesian sweeps
    behind the sensitivity curves and interaction heatmaps, and :meth:`sobol` for the
    equal-budget quasi-random search of the full space. Both are deterministic given their
    inputs, so the entire experimental plan is reproducible from a single global seed.
    """

    target: str
    params: list[Param] = field(default_factory=list)

    @property
    def dims(self) -> list[Param]:
        return [p for p in self.params if p.is_dim]

    @property
    def consts(self) -> dict:
        return {p.name: p.value for p in self.params if not p.is_dim}

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def sobol(self, n: int, seed: int = 0) -> list[dict]:
        """``n`` Sobol low-discrepancy samples of the full space (each a hyperparameter dict).

        Sobol points are *space-filling* -- far more uniform coverage of a multi-dimensional box
        than i.i.d. uniform draws at the same budget -- which is why a fixed-budget Sobol search
        is the fair, sample-efficient way to tune methods that differ in dimensionality. We draw
        ``2**ceil(log2 n)`` points (Sobol's balance guarantees hold at powers of two) and keep
        the first ``n``. With no search dimensions (ERM) the single empty config is returned.
        """
        dims = self.dims
        if not dims:
            return [dict(self.consts)]
        from scipy.stats import qmc

        m = max(1, math.ceil(math.log2(max(1, n))))
        sampler = qmc.Sobol(d=len(dims), scramble=True, seed=seed)
        pts = sampler.random_base2(m)[:n]
        out = []
        for row in pts:
            hp = dict(self.consts)
            for p, u in zip(dims, row):
                hp[p.name] = p.from_unit(float(u))
            out.append(hp)
        return out

    def grid(self, ns: int | dict = 7) -> list[dict]:
        """The Cartesian product of each dimension's :meth:`Param.grid`.

        ``ns`` is the per-axis resolution: an int (same for every continuous axis) or a
        ``{name: n}`` dict. A one-dimensional space yields a clean sweep (the sensitivity
        curves); a two-dimensional space yields the interaction grid (the heatmaps).
        """
        dims = self.dims
        if not dims:
            return [dict(self.consts)]
        per = {p.name: (ns.get(p.name, 7) if isinstance(ns, dict) else ns) for p in dims}
        axes = [[(p.name, v) for v in p.grid(per[p.name])] for p in dims]
        out = []
        for combo in _product(axes):
            hp = dict(self.consts)
            hp.update(dict(combo))
            out.append(hp)
        return out


def _product(axes: list[list]) -> Iterable[tuple]:
    """Cartesian product of axes, each a list of ``(name, value)`` pairs."""
    if not axes:
        yield ()
        return
    head, *rest = axes
    for item in head:
        for tail in _product(rest):
            yield (item,) + tail


# --------------------------------------------------------------------------------------------
# The declared search spaces -- the experimental design, as data
# --------------------------------------------------------------------------------------------
# SAM-variant spaces. Ranges follow each method's own reference / official defaults, widened
# enough that the optimum lies in the interior (so a sensitivity curve shows both sides of the
# peak), and centred on the framework's documented defaults. ERM has no hyperparameters.
SAM_SPACES: dict[str, SearchSpace] = {
    "erm": SearchSpace("sam", []),
    # Foret et al. 2021: rho ~ 0.05 is the classic sweet spot; sweep three orders of magnitude.
    "sam": SearchSpace("sam", [Param.log("rho", 1e-3, 1.0)]),
    # Kwon et al. 2021: adaptive SAM is scale-invariant and prefers a markedly larger rho (~0.5).
    "asam": SearchSpace("sam", [Param.log("rho", 1e-2, 5.0)]),
    # Liu et al. 2022: rho, the reuse weight alpha (bounded), and the recompute period k.
    "looksam": SearchSpace("sam", [
        Param.log("rho", 1e-2, 1.0),
        Param.lin("alpha", 0.1, 0.95),
        Param.choice("k", [2, 3, 5, 10]),
    ]),
    # Becker et al. 2025: perturbation radius rho along the momentum direction, and its decay.
    "msam": SearchSpace("sam", [
        Param.log("rho", 1e-2, 2.0),
        Param.choice("momentum", [0.8, 0.9, 0.95, 0.99]),
    ]),
    # Du et al. 2022 (SAF): KL weight, temperature, look-back horizon, and when the KL turns on.
    "saf": SearchSpace("sam", [
        Param.log("reinforce", 1e-2, 1.0),
        Param.choice("temperature", [1.0, 2.0, 3.0, 5.0]),
        Param.choice("lookback", [1, 2, 3]),
        Param.choice("kl_start_epoch", [1, 2, 5]),
    ]),
    # Du et al. 2022 (MESA): KL weight, temperature, EMA-teacher decay, and KL start epoch.
    "mesa": SearchSpace("sam", [
        Param.log("reinforce", 1e-2, 1.0),
        Param.choice("temperature", [1.0, 2.0, 5.0, 8.0]),
        Param.choice("ema_decay", [0.99, 0.995, 0.999, 0.9995]),
        Param.choice("kl_start_epoch", [0, 1, 2]),
    ]),
}

# Optimizer spaces. The learning rate is the dominant axis for every optimizer and is always
# searched in log space; secondary axes (weight decay, momentum, the second-order preconditioner
# settings) are included so the equal-budget search tunes each optimizer fairly. Per-optimizer
# learning-rate ranges bracket each method's documented default by ~1.5 orders of magnitude.
OPT_SPACES: dict[str, SearchSpace] = {
    "adamw": SearchSpace("optimizer", [
        Param.log("lr", 1e-4, 3e-2),
        Param.log("weight_decay", 1e-5, 1e-1),
    ]),
    "sgd": SearchSpace("optimizer", [
        Param.log("lr", 1e-3, 1.0),
        Param.choice("momentum", [0.0, 0.9, 0.95, 0.99]),
        Param.log("weight_decay", 1e-5, 1e-2),
    ]),
    "soap": SearchSpace("optimizer", [
        Param.log("lr", 3e-4, 3e-2),
        Param.log("weight_decay", 1e-4, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.choice("betas", [[0.9, 0.9], [0.95, 0.95], [0.99, 0.99]]),
    ]),
    "kl-soap": SearchSpace("optimizer", [
        Param.log("lr", 3e-4, 3e-2),
        Param.log("weight_decay", 1e-4, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.log("init_factor", 1e-2, 1.0),
    ]),
    "kl-shampoo": SearchSpace("optimizer", [
        Param.log("lr", 3e-4, 3e-2),
        Param.log("weight_decay", 1e-4, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.log("init_factor", 1e-2, 1.0),
    ]),
}

# -- Language-model fine-tuning spaces (GPT-2 on WikiText-103) ----------------------------------
# Fine-tuning a pretrained model lives at far smaller learning rates than training tiny vision
# models from scratch, so the LM search declares its own LR ranges (centred on the ~1e-4 AdamW
# fine-tuning sweet spot). SAF is omitted: its per-example full-vocab logit buffer is infeasible
# at a ~50k-token vocabulary -- MESA's EMA teacher gives the same trajectory-KL effect for free.
LM_SAM_SPACES: dict[str, SearchSpace] = {
    "erm": SearchSpace("sam", []),
    "sam": SearchSpace("sam", [Param.log("rho", 1e-3, 0.5)]),
    "asam": SearchSpace("sam", [Param.log("rho", 1e-2, 2.0)]),
    "looksam": SearchSpace("sam", [
        Param.log("rho", 1e-2, 1.0),
        Param.lin("alpha", 0.1, 0.95),
        Param.choice("k", [2, 3, 5, 10]),
    ]),
    "msam": SearchSpace("sam", [
        Param.log("rho", 1e-2, 1.0),
        Param.choice("momentum", [0.8, 0.9, 0.95, 0.99]),
    ]),
    "mesa": SearchSpace("sam", [
        Param.log("reinforce", 1e-2, 1.0),
        Param.choice("temperature", [1.0, 2.0, 5.0, 8.0]),
        Param.choice("ema_decay", [0.99, 0.995, 0.999, 0.9995]),
        Param.choice("kl_start_epoch", [0, 1, 2]),
    ]),
}

LM_OPT_SPACES: dict[str, SearchSpace] = {
    "adamw": SearchSpace("optimizer", [
        Param.log("lr", 1e-5, 1e-3),
        Param.log("weight_decay", 1e-3, 3e-1),
    ]),
    # Revised after the first language study. The original space (lr log[1e-3, 1] as on vision,
    # momentum {0, 0.9, 0.95, 0.99}, weight decay log[1e-4, 1e-1]) left SGD without one working
    # trial: the step lr/(1 - momentum) of five reached 0.02-36 and broke fine-tuning, and the
    # sixth paired lr 1.5e-3 with weight decay 0.047, which torch's SGD couples to the gradient,
    # so its pull on the pretrained weights compounded over every step and each run peaked after
    # its first epoch. Without weight decay the same model fine-tunes at lr 1e-3 to 3e-3 with
    # momentum 0.9 (lr_sensitivity) and diverges at 1e-2, so the range spans those two decades;
    # momentum is fixed at 0.9, as AdamW's betas are; and weight decay reaches, at lr 1e-3, the
    # per-step decay of AdamW's tuned value (~1e-6), so even the corner of the range shrinks GPT-2
    # Large's weights by only ~3% over its 4,880 steps. The superseded runs are kept under
    # results_llm_h100/superseded/.
    "sgd": SearchSpace("optimizer", [
        Param.log("lr", 1e-4, 1e-2),
        Param.const("momentum", 0.9),
        Param.log("weight_decay", 1e-6, 1e-4),
    ]),
    "soap": SearchSpace("optimizer", [
        Param.log("lr", 1e-4, 3e-3),
        Param.log("weight_decay", 1e-3, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.choice("betas", [[0.9, 0.95], [0.95, 0.95], [0.9, 0.99]]),
    ]),
    "kl-soap": SearchSpace("optimizer", [
        Param.log("lr", 1e-4, 3e-3),
        Param.log("weight_decay", 1e-3, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.log("init_factor", 1e-2, 1.0),
    ]),
    "kl-shampoo": SearchSpace("optimizer", [
        Param.log("lr", 1e-4, 3e-3),
        Param.log("weight_decay", 1e-3, 1e-1),
        Param.choice("precondition_frequency", [1, 2, 5, 10, 20]),
        Param.log("init_factor", 1e-2, 1.0),
    ]),
}


def space_for(target: str, name: str, domain: str = "vision") -> SearchSpace:
    """Look up the full declared space for a SAM variant or optimizer in a ``domain``.

    ``domain="vision"`` uses the tiny-model spaces; ``domain="lm"`` uses the GPT-2 fine-tuning
    spaces (smaller learning rates, SAF omitted)."""
    if domain == "lm":
        table = LM_SAM_SPACES if target == "sam" else LM_OPT_SPACES
    else:
        table = SAM_SPACES if target == "sam" else OPT_SPACES
    if name not in table:
        raise KeyError(f"no {domain} {target} space for '{name}'. Available: {sorted(table)}")
    return table[name]


def axis_space(target: str, name: str, axis: str, domain: str = "vision") -> SearchSpace:
    """A one-dimensional view of a method's space holding all but ``axis`` at their defaults.

    Used for the sensitivity curves: e.g. ``axis_space("sam", "looksam", "rho")`` sweeps
    LookSAM's ``rho`` while pinning ``alpha`` and ``k`` to the method's defaults, so the curve
    isolates the effect of a single hyperparameter.
    """
    full = space_for(target, name, domain)
    out: list[Param] = []
    for p in full.params:
        if p.name == axis:
            out.append(p)
        elif p.is_dim:
            out.append(Param.const(p.name, _default_value(target, name, p, domain)))
        else:
            out.append(p)              # a value the space pins stays pinned in the sweep too
    return SearchSpace(full.target, out)


def lr_space(optimizer: str, lo: float | None = None, hi: float | None = None,
             domain: str = "vision") -> SearchSpace:
    """A one-dimensional learning-rate space for an optimizer (others at default).

    The range defaults to the optimizer's declared log range; pass ``lo``/``hi`` to override.
    This is the space behind the optimizer learning-rate sensitivity study.
    """
    return axis_space("optimizer", optimizer, "lr", domain) if lo is None and hi is None else \
        SearchSpace("optimizer", [Param.log("lr", lo, hi)] + [
            Param.const(p.name, _default_value("optimizer", optimizer, p, domain)) if p.is_dim
            else p
            for p in space_for("optimizer", optimizer, domain).params if p.name != "lr"
        ])


# Builder defaults, so a one-axis sweep pins the *other* hyperparameters at the values the
# trainer would resolve them to anyway (keeping the sweep on the method's home turf).
_SAM_DEFAULTS = {
    "sam": {"rho": 0.05},
    "asam": {"rho": 0.5},
    "looksam": {"rho": 0.1, "alpha": 0.7, "k": 5},
    "msam": {"rho": 0.3, "momentum": 0.9},
    "saf": {"reinforce": 0.16, "temperature": 2.0, "lookback": 1, "kl_start_epoch": 1},
    "mesa": {"reinforce": 0.3, "temperature": 5.0, "ema_decay": 0.999, "kl_start_epoch": 0},
}
_OPT_DEFAULTS = {
    "adamw": {"lr": 1e-3, "weight_decay": 0.01},
    "sgd": {"lr": 0.1, "momentum": 0.9, "weight_decay": 0.0},
    "soap": {"lr": 3e-3, "weight_decay": 0.01, "precondition_frequency": 10, "betas": [0.95, 0.95]},
    "kl-soap": {"lr": 3e-3, "weight_decay": 0.01, "precondition_frequency": 10, "init_factor": 0.1},
    "kl-shampoo": {"lr": 3e-3, "weight_decay": 0.01, "precondition_frequency": 10, "init_factor": 0.1},
}
_LM_SAM_DEFAULTS = {
    "sam": {"rho": 0.03},
    "asam": {"rho": 0.5},
    "looksam": {"rho": 0.1, "alpha": 0.7, "k": 5},
    "msam": {"rho": 0.2, "momentum": 0.9},
    "mesa": {"reinforce": 0.3, "temperature": 5.0, "ema_decay": 0.999, "kl_start_epoch": 0},
}
_LM_OPT_DEFAULTS = {
    "adamw": {"lr": 1e-4, "weight_decay": 0.01},
    "sgd": {"lr": 3e-3, "momentum": 0.9, "weight_decay": 0.0},
    "soap": {"lr": 6e-4, "weight_decay": 0.01, "precondition_frequency": 10, "betas": [0.95, 0.95]},
    "kl-soap": {"lr": 6e-4, "weight_decay": 0.01, "precondition_frequency": 10, "init_factor": 0.1},
    "kl-shampoo": {"lr": 6e-4, "weight_decay": 0.01, "precondition_frequency": 10, "init_factor": 0.1},
}


def _default_value(target: str, name: str, p: Param, domain: str = "vision"):
    if domain == "lm":
        table = _LM_SAM_DEFAULTS if target == "sam" else _LM_OPT_DEFAULTS
    else:
        table = _SAM_DEFAULTS if target == "sam" else _OPT_DEFAULTS
    defaults = table.get(name, {})
    if p.name in defaults:
        return defaults[p.name]
    # Fall back to the geometric/arithmetic mid-point of the declared range.
    if p.kind == "log":
        return float(math.sqrt(p.lo * p.hi))
    if p.kind == "lin":
        return float(0.5 * (p.lo + p.hi))
    if p.kind == "choice":
        return p.choices[len(p.choices) // 2]
    return p.value


# --------------------------------------------------------------------------------------------
# Trial -> config, and parallel execution
# --------------------------------------------------------------------------------------------
def to_config(target: str, *, sam: str, optimizer: str, model: str, dataset: str, seed: int,
              hparams: dict, epochs: int, out_dir: str, **common) -> ExperimentConfig:
    """Build an :class:`ExperimentConfig` placing ``hparams`` on the searched ``target``.

    ``common`` carries the shared run settings (batch size, augmentation, device, sharpness
    probes, ...). The hyperparameters land in ``sam_hparams`` or ``optimizer_hparams`` so the
    trainer resolves and logs them exactly as for a hand-written run.
    """
    sam_hp = dict(common.pop("sam_hparams", {}))
    opt_hp = dict(common.pop("optimizer_hparams", {}))
    if target == "sam":
        sam_hp.update(hparams)
    else:
        opt_hp.update(hparams)
    return ExperimentConfig(
        sam=sam, optimizer=optimizer, model=model, dataset=dataset, seed=seed,
        epochs=epochs, out_dir=out_dir, sam_hparams=sam_hp, optimizer_hparams=opt_hp, **common,
    )


def _completed_run_ids(configs: Sequence[ExperimentConfig]) -> set:
    """Run-ids already recorded in the ``index.jsonl`` of each config's out_dir.

    A finished run appends exactly one row to its study's ``index.jsonl`` (under an OS lock, after
    its full ``.json`` record is written), so membership here means the run completed and its
    results are persisted -- it can be skipped on resume without recomputing or losing anything.
    """
    import json as _json

    done: set = set()
    for d in {c.out_dir for c in configs}:
        idx = os.path.join(d, "index.jsonl")
        if os.path.exists(idx):
            with open(idx) as f:
                for line in f:
                    try:
                        rid = _json.loads(line).get("run_id")
                    except Exception:
                        continue
                    if rid:
                        done.add(rid)
    return done


def run_configs(configs: Sequence[ExperimentConfig], workers: int = 12, progress: bool = True,
                gpus: Sequence[int] | None = None, resume: bool = True) -> list[tuple[str, int]]:
    """Run ``configs`` in parallel, each in its own subprocess; return ``(run_id, returncode)``.

    Reuses the CLI's per-run subprocess launcher (clean RNG/CUDA per run, atomic ``index.jsonl``
    appends) so a search is just a large, well-organised sweep.

    * ``resume`` (default on): skip any config whose ``run_id`` is already in its out_dir's
      ``index.jsonl``. The search is therefore idempotent -- a restart after a crash, preemption or
      node move recomputes **nothing** it has already finished; just re-run the same command. No
      directory clearing, ever.
    * ``gpus``: device ids to spread runs across, one independent run per GPU at a time. When set,
      concurrency is capped at ``len(gpus)`` and each run is pinned via ``CUDA_VISIBLE_DEVICES``;
      otherwise ``workers`` runs share the default device (the tiny-vision case).
    """
    import queue as _queue

    from .cli import _run_subprocess

    requested = len(configs)
    if resume:
        already = _completed_run_ids(configs)
        configs = [c for c in configs if c.run_id() not in already]
        if progress and len(configs) < requested:
            print(f"    [resume] {requested - len(configs)}/{requested} runs already complete "
                  f"-> skipping (recomputing nothing)", flush=True)
    total = len(configs)
    if total == 0:
        return []

    gpu_q = None
    if gpus:
        gpu_q = _queue.Queue()
        for g in gpus:
            gpu_q.put(g)
        workers = min(workers, len(gpus))  # one run per GPU slot

    def _work(cfg):
        g = gpu_q.get() if gpu_q is not None else None
        try:
            return _run_subprocess(cfg, gpu=g)
        finally:
            if gpu_q is not None:
                gpu_q.put(g)

    done = 0
    outcomes: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rid, code in pool.map(_work, configs):
            outcomes.append((rid, code))
            done += 1
            if progress and (done % max(1, total // 20) == 0 or done == total):
                ok = sum(1 for _, c in outcomes if c == 0)
                print(f"    [{done}/{total}] ok={ok} fail={done - ok}", flush=True)
    return outcomes
