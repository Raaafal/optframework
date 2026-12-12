"""The supplementary vision study: its design, its stages and the machinery that runs them.

``supplementary_runs.py`` (repository root) is the command; this module is what it runs. The
study repeats the vision benchmark under a revised protocol (``SUPPLEMENTARY_RUNS.md``):

==============  ==================================================================  ============
stage           what it runs                                                        feeds
==============  ==================================================================  ============
``opt_search``  a Sobol search of every optimizer on every task (ERM)               the two below
``sam_search``  a Sobol search of every sharpness method under every optimizer,     ``headline``
                on the reference task, at that optimizer's own tuned settings
``headline``    every task x optimizer x sharpness method, at the selected          the tables
                settings, on fresh seeds
``timing``      the time per training step of every headline cell, measured alone   the tables
==============  ==================================================================  ============

Each stage's selection is made once, on validation, from that stage's complete index, and frozen
in ``<out-dir>/selection.json``; a relaunch reuses it. A run already recorded is never run again
(:class:`~optframework.search.CompletedRuns`), a run that failed is retried a bounded number of
times, and a run that keeps failing is recorded in ``attempts.json`` and left out, so no single
run holds the study up. Two things do stop it, with the reason: a machine on which nothing runs
(:class:`StageFailed`), and a search that lost too many of its trials to select from
(:class:`SelectionError`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import studies as S
from .config import EXECUTION_FIELDS, ExperimentConfig, identity_signature
from .search import (NOT_STARTED, SUPPLEMENTARY_DOMAIN, CompletedRuns, _unique_experiments,
                     run_configs, space_for, to_config)

STAGES = ("opt_search", "sam_search", "headline", "timing")

# A stage none of whose runs has ever completed, and in which this many runs or more were started
# in one pass and every one failed, is a broken environment (no GPU, no data, a broken install),
# not a set of bad configurations: the stage stops instead of charging each run an attempt. Once
# one run of a stage has completed the rule no longer applies, and failures are told apart by
# the check of the machine (``health``).
SYSTEMIC_MIN_RUNS = 16

# Two things end a pass early, so that the machine is checked at once and not after the whole
# pass, which can be half a day away: no further run is started, and the runs in progress finish.
#   * A run that reached its time limit. No planned run comes near the limit, so this is a hang,
#     most likely of a GPU, which would hold every run handed to it for the same time.
#   * This many failed runs in one pass, while the stage has not yet had a clean check of the
#     machine. A GPU that fails every run handed to it is then dropped within minutes. After one
#     clean check the failures are the runs' own, and a pass runs to its end.
EARLY_CHECK_FAILURES = 16
TIMEOUT_CODE = 124              # the exit status of a run stopped at its time limit (cli._call)

# In the timing stage one GPU measures one configuration at a time. A GPU stops taking
# measurements until the machine has been checked after one measurement that reached its time
# limit, and, while the stage has not yet had a clean check, after this many failures in a row.
SLOT_FAILURE_STREAK = 2

# Seconds a stage waits after a pass whose failures were charged to their runs, before it tries
# them again: a passing fault (a full disk being cleared, a driver settling) gets a moment.
RETRY_PAUSE = 30.0

# The exit status recorded for a run that ended without an error and without a record of its
# result. It counts as failed: a stage that waited for its record would start it for ever.
NO_RECORD = "no record"

# A search cell (one method on one task or under one optimizer) is selected from only if at least
# this share of its trials have every seed recorded. Below it the stage lost too much to failures
# for its winner to mean anything, and the study stops instead of freezing that winner.
MIN_COMPLETE_FRACTION = 0.5


# --------------------------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------------------------
@dataclass
class Design:
    """Everything that sets the size and shape of the study. Written to ``design.json`` at the
    first launch into a results directory; later launches read it from there."""

    name: str = "supplementary"
    optimizers: tuple = ("adamw", "sgd", "soap", "kl-soap", "kl-shampoo")
    sams: tuple = ("erm", "sam", "asam", "looksam", "msam", "saf", "mesa")
    models: tuple = ("resnet", "cnn", "mlp", "vit")
    datasets: tuple = ("cifar10", "fashionmnist")
    reference: tuple = ("resnet", "cifar10")   # the task the sharpness search runs on
    opt_trials: int = 32                       # Sobol trials per optimizer per task
    sam_trials: int = 16                       # Sobol trials per sharpness method per optimizer
    # The search seeds are disjoint from the headline's: a headline run never repeats a run its
    # settings were selected on, and never shares that run's validation split.
    search_seeds: tuple = (10, 11)
    final_seeds: tuple = (0, 1, 2, 3, 4)
    # Searches run the headline's horizon, so settings are selected where they are applied.
    search_epochs: int = 50
    final_epochs: int = 50
    probes: bool = True                        # the sharpness and Hessian probes on the headline
    domain: str = SUPPLEMENTARY_DOMAIN         # the search spaces (optframework/search.py)
    common: dict = field(default_factory=lambda: dict(
        batch_size=128, val_batch_size=256, val_fraction=0.1, augment=True,
        num_workers=2, device="cuda", data_root="./data", download=False))

    @property
    def epochs_search(self) -> int:            # the name studies.searched_space reads
        return self.search_epochs

    @property
    def tasks(self) -> list:
        """``(model, dataset)`` pairs in the order the headline lists them."""
        return [(m, ds) for ds in self.datasets for m in self.models]

    def to_json(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    @classmethod
    def from_json(cls, d: dict) -> "Design":
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**kw)


DESIGNS: dict[str, Design] = {
    # The study itself: about 30 hours, up to about 40, on four H100s at 32 concurrent runs
    # (``plan``; SUPPLEMENTARY_RUNS.md).
    "supplementary": Design(),
    # The whole pipeline in a few minutes on the offline synthetic problem, on a CPU if need be.
    # It checks that every stage runs and hands on to the next, not which method is best.
    "smoke": Design(
        name="smoke", optimizers=("adamw", "sgd", "soap"), sams=("erm", "sam", "saf", "mesa"),
        models=("cnn", "mlp"), datasets=("synthetic",), reference=("cnn", "synthetic"),
        opt_trials=2, sam_trials=2, search_seeds=(10,), final_seeds=(0, 1),
        search_epochs=2, final_epochs=2, probes=True,
        common=dict(batch_size=64, val_batch_size=128, val_fraction=0.1, augment=False,
                    num_workers=0, device="cpu", data_root="./data", download=False)),
}


def task_key(model: str, dataset: str) -> str:
    return f"{model}/{dataset}"


# --------------------------------------------------------------------------------------------
# Stage builders
# --------------------------------------------------------------------------------------------
def opt_search_configs(d: Design, out_root: str) -> list:
    """Stage 1: every optimizer's Sobol trials with ERM, on every task."""
    out = S.study_dir(out_root, "opt_search")
    cfgs = []
    for model, dataset in d.tasks:
        for opt in d.optimizers:
            for hp in space_for("optimizer", opt, d.domain).sobol(d.opt_trials, seed=0):
                for seed in d.search_seeds:
                    cfgs.append(to_config(
                        "optimizer", sam="erm", optimizer=opt, model=model, dataset=dataset,
                        seed=seed, hparams=hp, epochs=d.search_epochs, out_dir=out, **d.common))
    return cfgs


def sam_search_configs(d: Design, out_root: str, opt_tuned: dict) -> list:
    """Stage 2: every sharpness method's Sobol trials under every optimizer, on the reference
    task, at that optimizer's settings selected for that task (``opt_tuned``, stage 1). ERM, which
    has nothing to search, runs once per seed under each optimizer as the reference."""
    out = S.study_dir(out_root, "sam_search")
    model, dataset = d.reference
    cfgs = []
    for opt in d.optimizers:
        base = opt_tuned[task_key(model, dataset)][opt]
        for sam in d.sams:
            for hp in S.searched_space(d, "sam", sam).sobol(d.sam_trials, seed=0):
                for seed in d.search_seeds:
                    cfgs.append(to_config(
                        "sam", sam=sam, optimizer=opt, model=model, dataset=dataset, seed=seed,
                        hparams=hp, epochs=d.search_epochs, out_dir=out,
                        optimizer_hparams=dict(base), **d.common))
    return cfgs


def headline_configs(d: Design, out_root: str, opt_tuned: dict, sam_tuned: dict,
                     name: str = "headline", seeds=None, probes=None, **override) -> list:
    """Stage 3: every task x optimizer x sharpness method x seed, with each optimizer at the
    settings selected for the task and each sharpness method at the settings selected under that
    optimizer."""
    out = S.study_dir(out_root, name)
    probes = d.probes if probes is None else probes
    common = {**d.common, **override}
    cfgs = []
    for model, dataset in d.tasks:
        for opt in d.optimizers:
            for sam in d.sams:
                for seed in (d.final_seeds if seeds is None else seeds):
                    cfgs.append(to_config(
                        "sam", sam=sam, optimizer=opt, model=model, dataset=dataset, seed=seed,
                        hparams=dict(sam_tuned[opt].get(sam, {})),
                        optimizer_hparams=dict(opt_tuned[task_key(model, dataset)][opt]),
                        epochs=d.final_epochs, out_dir=out, log_sharpness=probes,
                        hessian_sharpness=probes, **common))
    return cfgs


def timing_configs(d: Design, out_root: str, opt_tuned: dict, sam_tuned: dict) -> list:
    """Stage 4: one configuration per headline cell (its first seed, no probes, no dataloader
    workers: the timed batches are held on the device)."""
    return headline_configs(d, out_root, opt_tuned, sam_tuned, name="timing",
                            seeds=d.final_seeds[:1], probes=False, num_workers=0)


def _check_config(d: Design, out_root: str, model: str, dataset: str, optimizer: str,
                  sam: str = "erm", seed: int = 0) -> ExperimentConfig:
    """A two-epoch run at the builders' defaults (the optimizer with the settings the search
    holds constant; SAF and MESA with their KL term active in the second epoch), written to
    ``<out_root>/preflight``, which holds no result of the study."""
    sam_hp = {"saf": {"lookback": 1, "kl_start_epoch": 0}, "mesa": {"kl_start_epoch": 0}}
    return ExperimentConfig(
        sam=sam, optimizer=optimizer, model=model, dataset=dataset, seed=seed, epochs=2,
        out_dir=S.study_dir(out_root, "preflight"),
        optimizer_hparams=dict(space_for("optimizer", optimizer, d.domain).consts),
        sam_hparams=dict(sam_hp.get(sam, {})), **d.common)


def canary_configs(d: Design, out_root: str) -> list:
    """The check runs the launcher makes before the first stage: one two-epoch run of every
    optimizer on every task, with the sharpness methods rotated so that every optimizer also
    meets every method. A broken environment, or a combination that cannot run at all, stops the
    study in its first minutes instead of after a stage has failed."""
    cfgs = []
    for t, (model, dataset) in enumerate(d.tasks):
        for o, opt in enumerate(d.optimizers):
            cfgs.append(_check_config(d, out_root, model, dataset, opt,
                                      sam=d.sams[(t + o) % len(d.sams)]))
    # With fewer tasks than methods the rotation above does not reach every pair: add the rest
    # on the reference task.
    seen = {(c.optimizer, c.sam) for c in cfgs}
    for opt in d.optimizers:
        for sam in d.sams:
            if (opt, sam) not in seen:
                cfgs.append(_check_config(d, out_root, *d.reference, opt, sam=sam))
    return cfgs


def probe_configs(d: Design, out_root: str, n: int, first_seed: int = 1000) -> list:
    """``n`` copies (seeds ``first_seed`` onwards) of the plainest check run: the first optimizer
    with ERM on the reference task. One is run on each GPU after a pass with failures, to tell a
    broken device from a failing configuration."""
    return [_check_config(d, out_root, *d.reference, d.optimizers[0], seed=first_seed + i)
            for i in range(n)]


def plan_fingerprint(d: Design, out_root: str) -> str:
    """A digest of what this code plans for ``d``: the design, the experiments of stage 1 and the
    sharpness trials of stage 2. A results directory stores it at its first launch; a later
    launch whose code plans something else (a changed search space, a changed default) is
    refused, because it would add a second study to the same indexes."""
    h = hashlib.sha256()
    design = d.to_json()
    # Where the runs execute is not part of the plan (nor of a run's identity).
    design["common"] = {k: v for k, v in design["common"].items() if k not in EXECUTION_FIELDS}
    design["common"]["device"] = str(design["common"].get("device", "")).split(":")[0]
    h.update(json.dumps(design, sort_keys=True).encode())
    for c in opt_search_configs(d, out_root):
        skel, nums = identity_signature(c.identity())
        # Nine significant digits: far finer than any two distinct trial values, and coarse
        # enough to hide the last-bit differences between library versions.
        h.update(skel.encode() + repr(tuple(float(f"{x:.9g}") for x in nums)).encode())
    for sam in d.sams:
        trials = S.searched_space(d, "sam", sam).sobol(d.sam_trials, seed=0)
        h.update(json.dumps([sam, _canonical(trials)], sort_keys=True).encode())   # nine digits too
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------
class SelectionError(RuntimeError):
    """A stage's index cannot supply a setting the next stage needs."""


def _jsonable(obj):
    return json.loads(json.dumps(
        obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _trial_key(config) -> tuple:
    """What a config computes, apart from its seed: the trial it is a seed of."""
    ident = config.identity()
    ident.pop("seed", None)
    return identity_signature(ident)


def index_rows(index: str) -> dict:
    """``{run_id: row}`` of an ``index.jsonl`` (the last row of a run id wins)."""
    rows = {}
    if os.path.exists(index):
        with open(index) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict) and row.get("run_id"):
                    rows[row["run_id"]] = row
    return rows


def row_counts(index: str) -> dict:
    """``{run_id: number of rows}`` of an ``index.jsonl``."""
    counts: dict = {}
    if os.path.exists(index):
        with open(index) as f:
            for line in f:
                try:
                    rid = json.loads(line).get("run_id")
                except Exception:
                    continue
                if rid:
                    counts[rid] = counts.get(rid, 0) + 1
    return counts


def check_failures(configs, codes: dict, index: str, before: dict) -> list:
    """Which of the check runs ``configs`` did not pass, as ``(run_id, reason)`` pairs.

    A check run passes if it has added a record to ``index`` since ``before``
    (:func:`row_counts`, taken before the runs were started) and that record is not one of a
    diverged run. Its exit status does not decide either way: a run that recorded its result and
    then ended badly has run, and a run that diverges ends without an error although, at the
    builders' defaults and after two epochs, divergence means that something is wrong."""
    after, rows, out = row_counts(index), index_rows(index), []
    for c in configs:
        rid = c.run_id()
        code = codes.get(rid, NO_RECORD)
        if after.get(rid, 0) <= before.get(rid, 0):
            out.append((rid, "ended without a record" if code == 0 else f"exit status {code}"))
        elif rows.get(rid, {}).get("diverged"):
            out.append((rid, f"diverged ({rows[rid].get('divergence', 'no reason recorded')})"))
    return out


def _validation_score(config, rows: dict, done: CompletedRuns):
    """The validation accuracy recorded for ``config``'s experiment: ``None`` if it has no record
    (it never finished), NaN if it diverged."""
    ids = done.run_ids([config])
    for rid in ([config.run_id()] if config.run_id() in ids else []) + sorted(ids):
        if rid in rows:
            value = rows[rid].get("best_val_acc")
            try:
                return float(value)
            except (TypeError, ValueError):
                return float("nan")
    return None


def _select_cells(d: Design, configs, index: str, target: str, cells) -> tuple[dict, list]:
    """Select ``target`` settings in every cell. ``cells`` yields ``(key, name, match)``: the
    selection goes to ``tuned[key][name]`` and is made among the trials of the configs that
    ``match``.

    The winner of a cell is the trial with the highest mean validation accuracy over its seeds
    (:func:`~optframework.analysis._best_config`; the first trial on an exact tie). Only trials
    whose every seed is recorded take part: a trial that lost a seed to a run that never finished
    must not win on the mean of the seeds that did. A recorded seed that diverged has no score,
    and a trial that lost seeds that way wins only if every trial lost at least as many. The
    selection is the winning trial's own settings, as the method ran them
    (:func:`~optframework.sam.effective_hparams`), so the next stage runs that trial's
    configuration and no other."""
    from .analysis import _best_config
    from .sam import effective_hparams

    done = CompletedRuns(configs)
    rows = index_rows(index)
    attr = "optimizer_hparams" if target == "optimizer" else "sam_hparams"
    tuned: dict = {}
    notes = []
    for key, name, match in cells:
        space = space_for(target, name, d.domain)
        if not space.dims:                                        # nothing to select (ERM)
            tuned.setdefault(key, {})[name] = dict(space.consts)
            continue
        trials: dict = {}
        for c in configs:
            if match(c):
                trials.setdefault(_trial_key(c), []).append(c)
        kept, means, lost = [], [], []
        for seeds in trials.values():
            scores = [_validation_score(c, rows, done) for c in seeds]
            if any(v is None for v in scores):
                continue
            finite = [v for v in scores if math.isfinite(v)]
            kept.append(seeds[0])
            means.append(sum(finite) / len(finite) if finite else float("nan"))
            lost.append(len(scores) - len(finite))
        if not kept or len(kept) < MIN_COMPLETE_FRACTION * len(trials):
            raise SelectionError(
                f"only {len(kept)} of the {len(trials)} trials of {target} '{name}' in cell "
                f"{key} have every seed recorded in {index}, too few to select its settings "
                f"from (at least {MIN_COMPLETE_FRACTION:.0%} are required)")
        if len(kept) < len(trials):
            notes.append(f"{key} / {name}: selected among the {len(kept)} of {len(trials)} "
                         f"trials that have every seed")
        best = _best_config(means, lost)
        if not math.isfinite(means[best]):
            notes.append(f"{key} / {name}: every trial diverged in every seed; its first trial "
                         f"is carried forward and will diverge again")
        elif lost[best]:
            notes.append(f"{key} / {name}: the selected trial diverged in {lost[best]} of its "
                         f"seeds, as every other trial did at least as often")
        hp = dict(getattr(kept[best], attr))
        tuned.setdefault(key, {})[name] = _jsonable(
            effective_hparams(name, hp) if target == "sam" else hp)
    return tuned, notes


def select_optimizers(d: Design, out_root: str, configs) -> tuple[dict, list]:
    """``{task: {optimizer: settings}}`` from stage 1: each optimizer's trial with the best mean
    validation accuracy on that task."""
    index = os.path.join(S.study_dir(out_root, "opt_search"), "index.jsonl")
    cells = [(task_key(m, ds), opt,
              lambda c, m=m, ds=ds, opt=opt: (c.model, c.dataset, c.optimizer) == (m, ds, opt))
             for m, ds in d.tasks for opt in d.optimizers]
    return _select_cells(d, configs, index, "optimizer", cells)


def select_sams(d: Design, out_root: str, configs) -> tuple[dict, list]:
    """``{optimizer: {method: settings}}`` from stage 2: each sharpness method's trial with the
    best mean validation accuracy under that optimizer."""
    index = os.path.join(S.study_dir(out_root, "sam_search"), "index.jsonl")
    cells = [(opt, sam, lambda c, opt=opt, sam=sam: (c.optimizer, c.sam) == (opt, sam))
             for opt in d.optimizers for sam in d.sams]
    return _select_cells(d, configs, index, "sam", cells)


# --------------------------------------------------------------------------------------------
# Small stores: JSON files written atomically
# --------------------------------------------------------------------------------------------
def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def attempt_key(config) -> str:
    """The key a run's failures are counted under: its stage (the name of its results directory)
    and its experiment (:meth:`~optframework.config.ExperimentConfig.identity`, numbers at nine
    significant digits). A run id would not do: it also hashes how the results and data
    directories are spelled and the number of dataloader workers, so a relaunch that spells one
    of them differently would start every count again."""
    skel, nums = identity_signature(config.identity())
    digest = hashlib.sha256(
        (skel + repr(tuple(float(f"{x:.9g}") for x in nums))).encode()).hexdigest()[:20]
    return f"{os.path.basename(os.path.normpath(config.out_dir))}/{digest}"


class Attempts:
    """How often each run has failed, kept in ``<out-dir>/attempts.json`` across launches. A run
    that has failed ``limit`` times is given up: it is not started again (until ``reset``), and
    the stage counts as finished without it. A run is named by its config (:func:`attempt_key`)
    or, for a caller that keeps its own keys, by a string."""

    def __init__(self, path: str, limit: int = 3):
        self.path, self.limit = path, int(limit)
        self._lock = threading.Lock()
        self._data = read_json(path, {}) or {}

    @staticmethod
    def _key(run) -> str:
        return run if isinstance(run, str) else attempt_key(run)

    def count(self, run) -> int:
        return int(self._data.get(self._key(run), {}).get("failures", 0))

    def given_up(self, run) -> bool:
        return self.count(run) >= self.limit

    def record_failures(self, failures) -> None:
        """``failures``: ``(run, stage, returncode)`` triples of one pass."""
        with self._lock:
            for run, stage, code in failures:
                entry = self._data.setdefault(self._key(run), {"failures": 0})
                entry.update(failures=entry["failures"] + 1, stage=stage, returncode=code,
                             last=time.strftime("%Y-%m-%d %H:%M:%S"))
                if not isinstance(run, str):
                    entry["run_id"] = run.run_id()
            write_json(self.path, self._data)

    def reset(self, keep_stages=()) -> int:
        """Forget every failure, except those of ``keep_stages``; returns how many runs were
        forgotten."""
        with self._lock:
            kept = {k: v for k, v in self._data.items() if v.get("stage") in set(keep_stages)}
            n = len(self._data) - len(kept)
            self._data = kept
            if os.path.exists(self.path):
                write_json(self.path, self._data)
            return n


# --------------------------------------------------------------------------------------------
# Cost model (for the plan and the progress lines only; nothing is selected or scheduled by it)
# --------------------------------------------------------------------------------------------
# The model is fitted to the 1,291 published headline runs made on the four-H100 node of the
# published study, 32 at a time (results/headline; 212.9 run-hours): a run of 50 epochs with the
# probes is costed at 50 x EPOCH_SECONDS[task][optimizer] x METHOD_FACTOR[model][method], and the
# two tables are the values that reproduce the summed run time of every (task, optimizer) cell
# and of every (model, method) pair. They do so to within 1%; a single run is within about 10%.
#
# What the published runs cannot tell:
#   * ResNet/CIFAR-10 was run on that node only with the KL optimizers (its AdamW, SGD and SOAP
#     runs were made on another node, an A100 shared by more runs, at 46 to 71 s per epoch).
#     Those three entries are the ResNet/Fashion-MNIST ones times 1.26, the ratio of the two
#     datasets on the KL cells.
#   * The KL optimizers are costed as recorded, i.e. with the published routing. With
#     convolution kernels routed to them (kernel_view) they do more work per step on cnn and
#     resnet, by an amount that has not been measured on a GPU; SOAP, which preconditions those
#     kernels already, is the upper estimate (``kl_as_soap``).
EPOCH_SECONDS = {
    ("mlp", "cifar10"): {"adamw": 6.8, "sgd": 6.9, "soap": 8.7, "kl-soap": 7.8, "kl-shampoo": 7.7},
    ("mlp", "fashionmnist"): {"adamw": 6.3, "sgd": 6.3, "soap": 9.4, "kl-soap": 7.8,
                              "kl-shampoo": 7.5},
    ("cnn", "cifar10"): {"adamw": 7.7, "sgd": 7.3, "soap": 12.4, "kl-soap": 7.8, "kl-shampoo": 7.7},
    ("cnn", "fashionmnist"): {"adamw": 7.2, "sgd": 6.8, "soap": 14.1, "kl-soap": 8.7,
                              "kl-shampoo": 8.5},
    ("resnet", "cifar10"): {"adamw": 15.6, "sgd": 16.4, "soap": 40.7, "kl-soap": 20.1,
                            "kl-shampoo": 18.7},
    ("resnet", "fashionmnist"): {"adamw": 12.4, "sgd": 13.0, "soap": 32.3, "kl-soap": 15.5,
                                 "kl-shampoo": 15.3},
    ("vit", "cifar10"): {"adamw": 7.6, "sgd": 7.4, "soap": 20.5, "kl-soap": 11.1,
                         "kl-shampoo": 12.8},
    ("vit", "fashionmnist"): {"adamw": 7.3, "sgd": 7.0, "soap": 24.3, "kl-soap": 14.0,
                              "kl-shampoo": 12.6},
}
# Run time of a sharpness method relative to ERM, by model (fitted with the table above).
METHOD_FACTOR = {
    "mlp": {"sam": 1.02, "asam": 1.03, "looksam": 1.05, "msam": 1.02, "saf": 1.05, "mesa": 1.03},
    "cnn": {"sam": 1.05, "asam": 1.06, "looksam": 1.06, "msam": 1.01, "saf": 1.03, "mesa": 1.01},
    "resnet": {"sam": 1.22, "asam": 1.24, "looksam": 1.19, "msam": 1.00, "saf": 1.09,
               "mesa": 1.02},
    "vit": {"sam": 1.06, "asam": 1.09, "looksam": 1.08, "msam": 1.02, "saf": 1.06, "mesa": 1.05},
}
# Seconds per epoch that the sharpness and Hessian probes took in those runs (a run's time less
# its per-epoch rows; the same for every optimizer and method to within a second). The headline
# runs the probes; a search run does not and is costed without them.
PROBE_SECONDS = {"mlp": 0.13, "cnn": 0.38, "resnet": 3.12, "vit": 0.39}
COST_MODEL_WORKERS = 32          # the concurrency the tables above were recorded at
DEFAULT_EPOCH_SECONDS = 10.0
# One timing measurement: a process start, the data, 360 training steps alone on a GPU. Assumed;
# nothing like it was recorded.
TIMING_SECONDS = 30.0


def run_cost(config, kl_as_soap: bool = False) -> float:
    """Estimated seconds of one run on the reference node at its recorded concurrency. With
    ``kl_as_soap`` a KL optimizer is costed at SOAP's time where that is higher: the upper
    estimate for the KL optimizers with convolution kernels routed to them."""
    times = EPOCH_SECONDS.get((config.model, config.dataset), {})
    per_epoch = times.get(config.optimizer, DEFAULT_EPOCH_SECONDS)
    if kl_as_soap and config.optimizer.startswith("kl-"):
        per_epoch = max(per_epoch, times.get("soap", per_epoch))
    per_epoch *= METHOD_FACTOR.get(config.model, {}).get(config.sam, 1.0)
    if not (config.log_sharpness or config.hessian_sharpness):
        per_epoch = max(0.5 * per_epoch, per_epoch - PROBE_SECONDS.get(config.model, 0.0))
    return config.epochs * per_epoch


def timing_hours(n: int, gpus: int = 4) -> float:
    """Estimated wall-clock hours of ``n`` timing measurements, one per GPU at a time."""
    return n * TIMING_SECONDS / max(1, gpus) / 3600.0


def stage_hours(configs, workers: int = COST_MODEL_WORKERS, kl_as_soap: bool = False) -> float:
    """Estimated wall-clock hours of a stage at ``workers`` concurrent runs. The per-run times
    were recorded at 32 concurrent runs and are not rescaled, so other counts are rough."""
    return sum(run_cost(c, kl_as_soap) for c in configs) / max(1, workers) / 3600.0


def fmt_hours(h: float) -> str:
    if not math.isfinite(h):
        return "?"
    if h < 1:
        return f"{h * 60:.0f} min"
    return f"{h:.1f} h"


# --------------------------------------------------------------------------------------------
# Running a stage
# --------------------------------------------------------------------------------------------
class StageFailed(RuntimeError):
    """Nothing can run: the stage's runs all fail and none has ever completed, or the check of the
    machine made after failed runs fails too. The environment is broken, not the configurations."""


@dataclass
class StageReport:
    name: str
    total: int = 0
    ran: int = 0
    complete: int = 0
    given_up: list = field(default_factory=list)
    seconds: float = 0.0


def _failures(todo, codes: dict, recorded, log=None, name: str = "") -> list:
    """``(config, exit status)`` of the runs of a pass that failed.

    A run that was not started (:data:`~optframework.search.NOT_STARTED`) is not one. Nor is a
    run whose result is recorded, whatever its exit status: a process that wrote its record and
    then ended badly (a crash while it shut down, a time limit reached after the last epoch) has
    done its work. A run that ended without an error and without a record is one
    (:data:`NO_RECORD`): a stage that waited for its record would start it for ever."""
    out, odd = [], []
    for c in todo:
        code = codes.get(c.run_id(), NO_RECORD)
        if code == NOT_STARTED:
            continue
        if recorded(c):
            if code != 0:
                odd.append((c.run_id(), code))
            continue
        out.append((c, NO_RECORD if code == 0 else code))
    if odd and log is not None:
        log(f"[{name}] note: {len(odd)} run(s) recorded their result and then ended with a "
            f"non-zero exit status (the first: {odd[0][0]}, status {odd[0][1]}); they are complete")
    return out


def _after_failures(name: str, n_failed: int, gpus, health, log) -> bool:
    """After a pass with failures, ask ``health`` whether the machine can still run. Returns
    whether the failures are the runs' own (and are to be charged to them). GPUs that fail their
    check run are taken out of ``gpus`` (in place) and the failures are not charged, since a
    device that fails every run handed to it empties the queue on its own; if nothing can run,
    :class:`StageFailed` is raised."""
    if health is None:
        return True
    usable = health(list(gpus))
    if usable is None:
        raise StageFailed(
            f"{n_failed} run(s) of '{name}' failed and the check run made afterwards failed too"
            + (" on every GPU" if gpus else "") + ", so the cause is the environment, not the "
            "configurations")
    lost = [g for g in gpus if g not in usable]
    if not lost:
        return True
    gpus[:] = [g for g in gpus if g in usable]
    log(f"[{name}] WARNING: GPU(s) {lost} failed a check run and are not used again in this "
        f"launch; the {n_failed} failure(s) of this pass are not counted against their runs. "
        f"Continuing on GPU(s) {list(gpus)}.")
    return False


def run_stage(name: str, configs, *, workers: int, gpus, attempts: Attempts,
              timeout: float | None = None, log_dir: str | None = None, log=print,
              pause: float | None = None, runner=None, health=None,
              runs_per_gpu: int | None = None) -> StageReport:
    """Run ``configs`` until each is recorded or given up; returns what happened.

    Each pass runs what is neither recorded nor given up. A run that fails (a non-zero exit or a
    time limit, and no record of a result: :func:`_failures`) is charged an attempt and tried
    again in the next pass; after ``attempts.limit`` failures it is given up. A run that
    diverges is not a failure: the trainer records it as diverged and it is complete.

    Failures caused by the machine are not charged. After a pass with failures ``health(gpus)``,
    if given, makes a check run on each GPU and returns the GPUs that passed (``None`` if
    nothing can run, which raises :class:`StageFailed`); GPUs that failed are removed from
    ``gpus`` in place, so the stages after this one do not use them either, and that pass's
    failures are not charged. A pass is cut short, and the check made at once, at the first run
    that reaches its time limit and, until one check has found every GPU working, at
    :data:`EARLY_CHECK_FAILURES` failures, so that a failed GPU is found early. If no run of the
    stage has ever completed and every run started in a pass of :data:`SYSTEMIC_MIN_RUNS` or
    more fails, :class:`StageFailed` is raised without a check.

    ``runs_per_gpu`` is how many runs share a GPU (default: ``workers`` spread over ``gpus``);
    given, it stays what it is when GPUs are dropped, and fewer runs are made at a time.
    ``runner`` (default :func:`~optframework.search.run_configs`) starts the runs of a pass."""
    runner = runner or run_configs
    pause = RETRY_PAUSE if pause is None else pause
    configs = _unique_experiments(configs)
    report = StageReport(name=name, total=len(configs))
    t_start = time.time()
    lock = threading.Lock()
    armed = health is not None          # no check has found the machine working yet
    while True:
        done = CompletedRuns(configs)
        todo = [c for c in configs if c not in done and not attempts.given_up(c)]
        report.complete = sum(1 for c in configs if c in done)
        if not todo:
            break
        per_gpu, n_workers = 1, workers
        if gpus:
            per_gpu = runs_per_gpu or max(1, math.ceil(workers / len(gpus)))
            n_workers = max(1, min(workers, per_gpu * len(gpus)))
        total_cost = sum(run_cost(c) for c in todo) or 1.0
        state = {"n": 0, "fail": 0, "cost": 0.0, "last": time.time(), "t0": time.time()}
        every = max(1, len(todo) // 40)
        stop = threading.Event()
        log(f"[{name}] {report.complete}/{report.total} complete; running {len(todo)} "
            f"({n_workers} at a time" + (f" on GPUs {list(gpus)}" if gpus else "") + ")")

        def on_result(cfg, code, seconds, state=state, todo=todo, total_cost=total_cost,
                      every=every, stop=stop, armed=armed, checked=health is not None):
            with lock:
                state["n"] += 1
                state["fail"] += code != 0
                state["cost"] += run_cost(cfg)
                now = time.time()
                if (state["n"] % every == 0 or now - state["last"] > 900
                        or state["n"] == len(todo)):
                    state["last"] = now
                    elapsed = now - state["t0"]
                    left = max(0.0, elapsed * (total_cost - state["cost"])
                               / max(state["cost"], 1e-9))
                    log(f"[{name}] {state['n']}/{len(todo)} of this pass done "
                        f"({state['fail']} failed), {fmt_hours(elapsed / 3600)} elapsed, about "
                        f"{fmt_hours(left / 3600)} left in this pass")
                if (checked and code != 0 and not stop.is_set() and (
                        code == TIMEOUT_CODE
                        or (armed and state["fail"] >= EARLY_CHECK_FAILURES))):
                    stop.set()
                    log(f"[{name}] "
                        + ("a run reached its time limit" if code == TIMEOUT_CODE
                           else f"{state['fail']} runs of this pass have failed")
                        + ": no further run is started until the machine has been checked")

        os.makedirs(configs[0].out_dir, exist_ok=True)
        codes = dict(runner(todo, workers=n_workers, gpus=list(gpus) if gpus else None,
                            runs_per_gpu=per_gpu, resume=False, progress=False, timeout=timeout,
                            log_dir=log_dir, on_result=on_result, die_with_parent=True,
                            stop=stop, catch_errors=True))
        started = [c for c in todo if codes.get(c.run_id(), NO_RECORD) != NOT_STARTED]
        report.ran += len(started)
        failures = _failures(started, codes, CompletedRuns(configs).__contains__, log, name)
        if not failures:
            continue
        if report.complete == 0 and len(failures) == len(started) >= SYSTEMIC_MIN_RUNS:
            raise StageFailed(
                f"no run of '{name}' has ever completed, and all {len(started)} runs started in "
                f"this pass failed, so the cause is the environment, not the configurations"
                + (f"; their output is in {log_dir}" if log_dir else ""))
        if _after_failures(name, len(failures), gpus, health, log):
            armed = False
            attempts.record_failures([(c, name, code) for c, code in failures])
            log(f"[{name}] {len(failures)} run(s) failed in this pass"
                + (f" (output kept in {log_dir})" if log_dir else "")
                + f"; each is tried {attempts.limit} times in all")
            time.sleep(pause)
    report.given_up = [c.run_id() for c in configs if c not in done and attempts.given_up(c)]
    report.seconds = time.time() - t_start
    if report.given_up:
        log(f"[{name}] finished without {len(report.given_up)} run(s) that failed "
            f"{attempts.limit} times (listed in {attempts.path})")
    return report


# --------------------------------------------------------------------------------------------
# The timing stage
# --------------------------------------------------------------------------------------------
def _canonical(value):
    """``value`` with numbers at nine significant digits and tuples as lists, so a setting read
    back from a file compares equal to the one it was written from."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(f"{float(value):.9g}")
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    return str(value)


def timing_key(cell) -> str:
    """What a timing measurement measures: the task, the optimizer and sharpness method, their
    settings and the batch size. ``cell`` is a config or a recorded row; the key does not depend
    on how the results directory is spelled, which a run id does."""
    get = cell.get if isinstance(cell, dict) else (lambda k: getattr(cell, k))
    return json.dumps([get("model"), get("dataset"), get("optimizer"), get("sam"),
                       get("batch_size"), _canonical(get("sam_hparams") or {}),
                       _canonical(get("optimizer_hparams") or {})], sort_keys=True)


def timing_rows(path: str) -> dict:
    """``{timing_key: row}`` of the timing results recorded in ``path`` (the last row of a key
    wins)."""
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if row.get("model") and row.get("optimizer"):
                        rows[timing_key(row)] = row
                except Exception:          # a torn line: the measurement is made again
                    continue
    return rows


def _measure_in_subprocess(cfg, gpu, out_path: str, timeout: float, log_dir) -> int:
    """Time ``cfg`` in a process of its own (``python -m optframework.timing``), pinned to
    ``gpu`` if one is given; the result row is appended to ``out_path``. Returns the exit status
    (124 for a time limit). The output is kept in ``log_dir`` only if the measurement fails."""
    from .cli import _PARENT_ENV, _PKG_ROOT, _call, _keep_earlier_log, _physical_gpu

    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(cfg.to_dict(), f)
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = _PKG_ROOT + (os.pathsep + env["PYTHONPATH"]
                                         if env.get("PYTHONPATH") else "")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = _physical_gpu(gpu)
        env[_PARENT_ENV] = str(os.getpid())          # the measurement ends with this launcher
        cmd = [sys.executable, "-m", "optframework.timing", "--config", path, "--out", out_path]
        if not log_dir:
            return _call(cmd, env, timeout)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, cfg.run_id() + ".log")
        _keep_earlier_log(log_path)
        with open(log_path, "w") as lf:
            code = _call(cmd, env, timeout, stdout=lf)
        if code == 0:
            os.remove(log_path)
        return code
    finally:
        os.remove(path)


def run_timing(configs, out_path: str, gpus, *, attempts: Attempts, timeout: float = 900.0,
               log_dir: str | None = None, log=print, health=None, measure=None,
               pause: float | None = None) -> StageReport:
    """Time every config not yet in ``out_path``, one per GPU at a time and nothing else on that
    GPU (one at a time without GPUs). A measurement that fails is retried like a run, with the
    same check of the machine in between (:func:`run_stage`). Before that check a GPU stops
    taking measurements after one that reached its time limit and, until one check has found
    every GPU working, after :data:`SLOT_FAILURE_STREAK` failures in a row, so a failed GPU does
    not fail, or hold for a quarter of an hour each, its whole share first. ``measure`` (default
    :func:`_measure_in_subprocess`) makes one measurement."""
    measure = measure or _measure_in_subprocess
    pause = RETRY_PAUSE if pause is None else pause
    report = StageReport(name="timing", total=len(configs))
    t_start = time.time()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    armed = health is not None

    def drain(queue, streak_limit):
        out, streak, hung = [], 0, False
        for cfg, gpu in queue:
            if hung or (streak_limit and streak >= streak_limit):
                break                        # the rest of this GPU's share waits for the check
            try:
                code = measure(cfg, gpu, out_path, timeout, log_dir)
            except Exception as e:           # could not even be launched (no disk, say)
                log(f"[timing] could not launch {cfg.run_id()}: {type(e).__name__}: {e}")
                code = f"launch error: {type(e).__name__}"
            out.append((cfg.run_id(), code))
            streak = 0 if code == 0 else streak + 1
            hung = health is not None and code == TIMEOUT_CODE
        return out

    while True:
        have = timing_rows(out_path)
        todo = [c for c in configs if timing_key(c) not in have and not attempts.given_up(c)]
        report.complete = sum(1 for c in configs if timing_key(c) in have)
        if not todo:
            break
        slots = list(gpus) if gpus else [None]
        log(f"[timing] {report.complete}/{report.total} measured; measuring {len(todo)} ("
            + (f"{len(slots)} at a time, each alone on its GPU)" if gpus else "one at a time)"))
        # One queue per slot, so no two measurements ever share a GPU.
        queues = [[(c, slot) for c in todo[i::len(slots)]] for i, slot in enumerate(slots)]
        limit = SLOT_FAILURE_STREAK if armed else 0
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            codes = dict(o for part in pool.map(lambda q: drain(q, limit), queues) for o in part)
        started = [c for c in todo if c.run_id() in codes]
        report.ran += len(started)
        have = timing_rows(out_path)
        failures = _failures(started, codes, lambda c: timing_key(c) in have, log, "timing")
        if not failures:
            continue
        if report.complete == 0 and len(failures) == len(started) >= SYSTEMIC_MIN_RUNS:
            raise StageFailed(
                f"no timing measurement has ever completed, and all {len(started)} started in "
                f"this pass failed" + (f"; their output is in {log_dir}" if log_dir else ""))
        if _after_failures("timing", len(failures), gpus, health, log):
            armed = False
            attempts.record_failures([(c, "timing", code) for c, code in failures])
            log(f"[timing] {len(failures)} measurement(s) failed in this pass"
                + (f" (output kept in {log_dir})" if log_dir else "")
                + f"; each is tried {attempts.limit} times in all")
            time.sleep(pause)
    report.given_up = [c.run_id() for c in configs
                       if timing_key(c) not in have and attempts.given_up(c)]
    report.seconds = time.time() - t_start
    if report.given_up:
        log(f"[timing] finished without {len(report.given_up)} measurement(s) that failed "
            f"{attempts.limit} times (listed in {attempts.path})")
    return report


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------
def _range_position(target: str, name: str, key: str, value, domain: str):
    """Where a value sits in its searched range: 0 at the low end, 1 at the high end (for a
    choice, by position in the list); ``None`` for a value that was not searched."""
    for p in space_for(target, name, domain).dims:
        if p.name != key:
            continue
        try:
            if p.kind == "log":
                return math.log(value / p.lo) / math.log(p.hi / p.lo)
            if p.kind == "lin":
                return (value - p.lo) / (p.hi - p.lo)
            choices = [list(c) if isinstance(c, (list, tuple)) else c for c in p.choices]
            v = list(value) if isinstance(value, (list, tuple)) else value
            return choices.index(v) / max(1, len(choices) - 1)
        except (ValueError, ZeroDivisionError, TypeError):
            return None
    return None


def _searched_trial(d: Design, name: str, selected: dict):
    """The Sobol trial of sharpness method ``name`` that ``selected`` came from. A selection
    holds the settings as the method runs them (:func:`~optframework.sam.effective_hparams`: SAF
    starts its KL term no earlier than its look-back), which for SAF can differ from the trial
    that was drawn. ``None`` if no trial of the current plan matches."""
    from .sam import effective_hparams

    want = _canonical(selected)
    for trial in S.searched_space(d, "sam", name).sobol(d.sam_trials, seed=0):
        if _canonical(_jsonable(effective_hparams(name, dict(trial)))) == want:
            return trial
    return None


def planned_headline(d: Design, out_root: str):
    """The headline configs of the frozen selections, or ``None`` while a selection is missing."""
    sel = read_json(os.path.join(out_root, "selection.json"), {}) or {}
    if not (sel.get("opt_tuned") and sel.get("sam_tuned")):
        return None
    return headline_configs(d, out_root, sel["opt_tuned"], sel["sam_tuned"])


def write_tables(d: Design, out_root: str, log=print) -> list:
    """Write the study's tables to ``<out_root>/tables`` from what its indexes hold of the planned
    runs; returns the files written. Reported numbers are test accuracy at the
    validation-selected epoch.

    A seed that diverged has no accuracy: it is left out of its cell's mean, interval and rank,
    and of the paired gain over ERM, so a cell that lost seeds is described by the seeds that
    survived. Every table therefore counts the diverged and the missing seeds beside the numbers
    (``n_diverged``, ``n_missing``)."""
    import numpy as np
    import pandas as pd

    from . import analysis as A

    tdir = os.path.join(out_root, "tables")
    os.makedirs(tdir, exist_ok=True)
    made = []

    def save(df, name):
        df.to_csv(os.path.join(tdir, name), index=False)
        made.append(name)

    # 1. The selected settings, with the position of the searched value in its range.
    sel = read_json(os.path.join(out_root, "selection.json"), {}) or {}
    rows = []
    for task, per_opt in sel.get("opt_tuned", {}).items():
        for opt, hp in per_opt.items():
            for k, v in hp.items():
                rows.append(dict(kind="optimizer", cell=task, name=opt, hyperparameter=k, value=v,
                                 searched_value=v,
                                 range_position=_range_position("optimizer", opt, k, v, d.domain)))
    for opt, per_sam in sel.get("sam_tuned", {}).items():
        for sam, hp in per_sam.items():
            trial = _searched_trial(d, sam, hp) or {}
            for k, v in hp.items():
                drawn = trial.get(k, v)
                rows.append(dict(kind="sam", cell=opt, name=sam, hyperparameter=k, value=v,
                                 searched_value=drawn,
                                 range_position=_range_position("sam", sam, k, drawn, d.domain)))
    if rows:
        df = pd.DataFrame(rows)
        df["range_position"] = df["range_position"].astype(float).round(3)
        save(df, "selected_hyperparameters.csv")

    # 2. The headline matrix, the gain of every method over ERM, and the ranks.
    hidx = os.path.join(S.study_dir(out_root, "headline"), "index.jsonl")
    if os.path.exists(hidx):
        runs = A.load(hidx)
        planned = planned_headline(d, out_root)
        if planned is not None:
            # Only the runs of the frozen selections: an index can hold others (a directory
            # continued under --accept-plan-change), and a cell must not be read from two plans.
            ids = CompletedRuns(planned).run_ids(planned)
            runs = runs[runs["run_id"].isin(ids)].reset_index(drop=True)
        metric = "test_acc_at_best_val"
        best = A.select_best(runs, report_metric=metric)
        best["n_diverged"] = (best["n_runs"] - best["n_seeds"]).astype(int)
        best["n_missing"] = (len(d.final_seeds) - best["n_runs"]).clip(lower=0).astype(int)
        cols = [c for c in ["model", "dataset", "optimizer", "sam", f"{metric}_mean", "ci_lo",
                            "ci_hi", "best_val_acc_sel", "n_seeds", "n_runs", "n_diverged",
                            "n_missing", "n_configs"] if c in best.columns]
        save(best[cols].sort_values(["dataset", "model", "optimizer", "sam"], kind="mergesort"),
             "headline.csv")
        with open(os.path.join(tdir, "headline.md"), "w") as f:
            f.write("# Supplementary study: test accuracy (%) at the validation-selected epoch, "
                    "mean over seeds [95% Student-t interval]\n")
            marked = set()
            for model, dataset in d.tasks:
                g = best[(best["model"] == model) & (best["dataset"] == dataset)]
                if not len(g):
                    continue
                f.write(f"\n## {model} / {dataset}\n\n| sam | " + " | ".join(d.optimizers)
                        + " |\n|" + "---|" * (len(d.optimizers) + 1) + "\n")
                for sam in d.sams:
                    cells = []
                    for opt in d.optimizers:
                        r = g[(g["sam"] == sam) & (g["optimizer"] == opt)]
                        if not len(r):
                            cells.append("-")
                            continue
                        r = r.iloc[0]
                        marks = "†" * int(r["n_diverged"]) + "‡" * int(r["n_missing"])
                        marked.update(marks)
                        if not np.isfinite(r[f"{metric}_mean"]):
                            cells.append("-" + marks)
                            continue
                        cells.append(f"{100 * r[f'{metric}_mean']:.2f}{marks} "
                                     f"[{100 * r['ci_lo']:.2f},{100 * r['ci_hi']:.2f}]")
                    f.write(f"| {sam} | " + " | ".join(cells) + " |\n")
            if "†" in marked:
                f.write("\nEach † marks one diverged seed. It has no accuracy and is left out of "
                        "the cell's mean and interval, so the cell is described by the seeds "
                        "that survived (`n_diverged` in headline.csv).\n")
            if "‡" in marked:
                f.write("\nEach ‡ marks one seed without a result: its run failed every attempt "
                        "or has not been made (`n_missing` in headline.csv).\n")
        made.append("headline.md")

        # Seed-paired gain of each method over ERM in the same (task, optimizer) cell.
        gains = []
        keyed = runs.set_index(["model", "dataset", "optimizer", "sam", "seed"])[metric]
        keyed = keyed[~keyed.index.duplicated()]
        lost = best.set_index(["model", "dataset", "optimizer", "sam"])["n_diverged"]
        for model, dataset in d.tasks:
            for opt in d.optimizers:
                for sam in d.sams:
                    if sam == "erm":
                        continue
                    diffs = []
                    for seed in d.final_seeds:
                        a = keyed.get((model, dataset, opt, sam, seed))
                        b = keyed.get((model, dataset, opt, "erm", seed))
                        if a is not None and b is not None and np.isfinite([a, b]).all():
                            diffs.append(float(a) - float(b))
                    if diffs:
                        mean, lo, hi = A.seed_ci(diffs)
                        gains.append(dict(
                            model=model, dataset=dataset, optimizer=opt, sam=sam,
                            gain_points=100 * mean, ci_lo=100 * lo, ci_hi=100 * hi,
                            n_pairs=len(diffs),
                            n_diverged=int(lost.get((model, dataset, opt, sam), 0)),
                            n_diverged_erm=int(lost.get((model, dataset, opt, "erm"), 0))))
        if gains:
            save(pd.DataFrame(gains), "gain_over_erm.csv")

        ranks = []
        for by, cell in (("sam", ["model", "dataset", "optimizer"]),
                         ("optimizer", ["model", "dataset", "sam"])):
            per_name = best.groupby(by)
            for name, (mr, lo, hi, n) in A.rank_table(best, by, cell, metric).items():
                g = per_name.get_group(name)
                ranks.append(dict(kind=by, name=name, mean_rank=round(mr, 3),
                                  rank_ci_lo=round(lo, 3), rank_ci_hi=round(hi, 3), n_cells=n,
                                  # A cell is ranked on the seeds that did not diverge.
                                  cells_with_diverged_seeds=int((g["n_diverged"] > 0).sum()),
                                  diverged_seeds=int(g["n_diverged"].sum()),
                                  missing_seeds=int(g["n_missing"].sum())))
        if ranks:
            save(pd.DataFrame(ranks).sort_values(["kind", "mean_rank", "name"], kind="mergesort"),
                 "rankings.csv")

    # 3. Time per step, and its ratio to AdamW with ERM on the same task.
    timing = timing_rows(os.path.join(S.study_dir(out_root, "timing"), "timing.jsonl"))
    if sel.get("opt_tuned") and sel.get("sam_tuned"):
        # As for the headline: only the cells of the frozen selections.
        cells = {timing_key(c) for c in timing_configs(d, out_root, sel["opt_tuned"],
                                                       sel["sam_tuned"])}
        timing = {k: r for k, r in timing.items() if k in cells}
    if timing:
        t = pd.DataFrame([{k: r.get(k) for k in (
            "model", "dataset", "optimizer", "sam", "seconds_per_step", "steps_per_epoch",
            "finite", "gpu_name", "batch_size")} for r in timing.values()])
        # A configuration that diverged while it was timed has no time.
        t["seconds_per_step"] = pd.to_numeric(t["seconds_per_step"], errors="coerce").where(
            t["finite"].fillna(False).astype(bool))
        ref = t[(t["optimizer"] == "adamw") & (t["sam"] == "erm")].set_index(
            ["model", "dataset"])["seconds_per_step"]
        ref = ref[~ref.index.duplicated()]
        t["relative_to_adamw_erm"] = [
            (row["seconds_per_step"] / ref.get((row["model"], row["dataset"]), float("nan")))
            for _, row in t.iterrows()]
        save(t.sort_values(["dataset", "model", "optimizer", "sam"], kind="mergesort"),
             "timing.csv")

    for name in made:
        log(f"    [table] {os.path.join(tdir, name)}")
    return made
