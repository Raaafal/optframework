"""Driver for the systematic hyperparameter search.

A single entry point that runs the whole, reproducible study plan -- the searches *and* the
publication figures -- with the scale set by a named preset.

    python hpsearch.py plan     --preset publication            # list studies, runs, time; trains nothing
    python hpsearch.py run      --preset publication --workers 12
    python hpsearch.py figures  --preset publication            # (re)build figures from results
    python hpsearch.py all      --preset quick                  # run + figures, smoke scale

``--models``, ``--optimizers``, ``--sams`` and ``--seeds`` narrow a preset to a subset of its
matrix (``--seeds`` sets the seeds of the final, headline runs). The configs are built exactly as
in the full run, so completed runs are recognised and skipped. For example, the language seed
supplement (seeds 3-4 for the GPT-2 Large AdamW and KL-Shampoo cells) is::

    python hpsearch.py run --preset llm-h100 --out-dir ./results_llm_h100 --only headline \\
        --models gpt2-large --optimizers adamw,kl-shampoo \\
        --sams erm,sam,asam,msam,mesa --seeds 3,4

``run`` executes the studies in dependency order, selecting each method's hyperparameters on the
validation split of the relevant search before they are reused downstream (so the headline matrix
is tuned, not guessed). Every study writes to ``<out-dir>/<study>/index.jsonl`` (the out-dir
defaults to ``./runs/<preset>``); figures land in ``<out-dir>/figures`` and tables in
``<out-dir>/tables``. Re-running is cheap: completed runs are skipped, a single study can be
selected with ``--only``, and the figures and tables can be rebuilt from the indexes at any time.
A study with failed runs stops the run before the studies that depend on it (``--keep-going``
continues), and the headline refuses to run a method at default hyperparameters because its
search is missing (``--allow-default-hparams`` permits it). A study that would build on the
winners of an unfinished search is refused as well (``--keep-going`` runs it on those provisional
winners), and one results directory takes one ``run`` at a time. A study whose index records runs but
none of the planned ones is refused too (``--allow-recompute`` runs into it anyway). When a
method's search space changes, its frozen selection no longer names a current trial: the method
is re-selected from its new trials alone and its superseded runs move to
``<out-dir>/superseded/``.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import time

from optframework import studies as S
from optframework.sam import effective_hparams
from optframework.search import (CompletedRuns, LauncherBusy, launcher_lock, run_configs,
                                 space_for)

STUDY_NAMES = ("lr_sensitivity", "opt_search", "interaction", "rho_sensitivity", "sam_search",
               "headline")


class _Stop(Exception):
    """A study had failed runs and --keep-going is off: stop before the dependent studies."""


def _resolve_device(name, dry=False):
    """The device runs use: ``--device`` as given, else CUDA when available, else the CPU (said
    out loud: a silent CPU fallback looks like a hang on a GPU study). A CUDA device without
    CUDA is an error, except in a dry run, which trains nothing."""
    import torch

    if name:
        if name.startswith("cuda") and not torch.cuda.is_available() and not dry:
            raise SystemExit(f"hpsearch: error: --device {name} but CUDA is not available")
        return name
    if torch.cuda.is_available():
        return "cuda"
    print("[device] CUDA is not available: running on the CPU (pass --device to choose)")
    return "cpu"


def _resolve_gpus(args, device):
    """GPU ids to pin runs to: explicit ``--gpus``, else every visible GPU (a single one too)
    when the runs use CUDA, else ``None`` (CPU runs)."""
    if args.gpus:
        return [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return list(range(torch.cuda.device_count())) or None
    return None


def _runs_per_gpu(preset, workers, gpus):
    """Concurrent runs per GPU: one language-model fine-tune per GPU (more do not fit), while
    the tiny vision runs share a GPU, so ``--workers`` of them are spread over the GPUs."""
    if not gpus:
        return 1
    return 1 if preset.domain == "lm" else max(1, math.ceil(workers / len(gpus)))


def _concurrency(preset, workers, gpus):
    return min(workers, len(gpus) * _runs_per_gpu(preset, workers, gpus)) if gpus else workers


def _csv(value):
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _narrow(option, wanted, available, preset_name):
    """The preset's ``available`` names restricted to ``wanted`` (preset order kept); every
    wanted name must belong to the preset."""
    if wanted is None:
        return tuple(available)
    unknown = [w for w in wanted if w not in available]
    if unknown:
        raise SystemExit(f"hpsearch: error: {option} {','.join(unknown)} not in preset "
                         f"'{preset_name}' (available: {','.join(available)})")
    return tuple(a for a in available if a in wanted)


def _filters_active(args):
    return any(getattr(args, k, None) for k in ("models", "optimizers", "sams", "seeds"))


def _only(args):
    """The studies named by ``--only`` (all when it is not given)."""
    names = _csv(getattr(args, "only", None))
    if not names:
        return set(STUDY_NAMES)
    unknown = [n for n in names if n not in STUDY_NAMES]
    if unknown:
        raise SystemExit(f"hpsearch: error: --only {','.join(unknown)}: no such study "
                         f"(studies: {','.join(STUDY_NAMES)})")
    return set(names)


def _apply_overrides(preset, args):
    """A copy of ``preset`` with the command-line overrides applied; the shared
    ``studies.PRESETS`` entry is never modified.

    ``--models`` narrows the headline models, ``--optimizers``/``--sams`` the method axes of
    every study, and ``--seeds`` replaces the seeds of the final (headline) runs. Each config is
    built exactly as the full preset builds it, so a narrowed run produces a subset of the full
    run's configs and recognises their completed runs. ``--fp32-lm-loss`` and
    ``--deterministic`` change what the runs compute, so they are new experiments."""
    common = dict(preset.common)
    if getattr(args, "device", None):
        common["device"] = args.device
    if getattr(args, "download", False):
        common["download"] = True
    if getattr(args, "fp32_lm_loss", False):
        common["fp32_lm_loss"] = True
    if getattr(args, "deterministic", False):
        common["deterministic"] = True
    changes = dict(common=common)
    if _filters_active(args):
        sams = _narrow("--sams", _csv(args.sams), preset.sams, preset.name)
        changes.update(
            headline_models=_narrow("--models", _csv(args.models), preset.headline_models,
                                    preset.name),
            optimizers=_narrow("--optimizers", _csv(args.optimizers), preset.optimizers,
                               preset.name),
            sams=sams,
            rho_variants=tuple(v for v in preset.rho_variants if v in sams),
        )
        if args.seeds:
            try:
                seeds = [int(s) for s in _csv(args.seeds)]
            except ValueError:
                raise SystemExit(f"hpsearch: error: --seeds expects comma-separated integers, "
                                 f"got '{args.seeds}'") from None
            if any(s < 0 for s in seeds):
                raise SystemExit(f"hpsearch: error: --seeds must be non-negative, got "
                                 f"'{args.seeds}'")
            changes["seeds_final"] = tuple(dict.fromkeys(seeds))
    return dataclasses.replace(preset, **changes)


# --------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------
def cmd_plan(args):
    preset = _apply_overrides(S.PRESETS[args.preset], args)
    only = _only(args)
    studies = [s for s in S.build_plan(preset, args.out_dir) if s.name in only]
    device = args.device or preset.common.get("device", "cuda")
    gpus = _resolve_gpus(args, device)
    lm = preset.domain == "lm"
    if lm:
        # A language study runs one fine-tune per GPU: its wall-clock is the single-GPU time over
        # the GPU count -- the GPUs given or visible, else one (planning on a host without GPUs).
        n_gpu = len(gpus) if gpus else 1
        eff, where = n_gpu, f"{n_gpu} GPU(s), one run per GPU"
    else:
        eff = _concurrency(preset, args.workers, gpus)
        where = f"{eff} concurrent run(s)" + (f" on {len(gpus)} GPU(s)" if gpus else "")
    summary = S.summarize_plan(studies, eff)
    print(f"\n=== Hyperparameter-search plan: preset='{preset.name}', {where} ===")
    gpu_col = f"{'GPU time':>12}" if lm else ""
    print(f"{'study':<18}{'runs':>7}{'run-epochs':>13}{gpu_col}{'est. time':>13}   purpose")
    print("-" * (98 if lm else 86))
    for r in summary["rows"]:
        g = f"{_fmt(r['gpu_seconds']):>12}" if lm else ""
        print(f"{r['study']:<18}{r['runs']:>7}{r['run_epochs']:>13}{g}"
              f"{_fmt(r['est_seconds']):>13}   {r['purpose']}")
    print("-" * (98 if lm else 86))
    g = f"{_fmt(summary['total_gpu_seconds']):>12}" if lm else ""
    print(f"{'TOTAL':<18}{summary['total_runs']:>7}"
          f"{sum(r['run_epochs'] for r in summary['rows']):>13}{g}"
          f"{_fmt(summary['total_seconds']):>13}")
    print(f"\nSeeds: search={list(preset.seeds_search)}, final={list(preset.seeds_final)}.  "
          f"Epochs: search={preset.epochs_search}, final={preset.epochs_final}.")
    print(f"Primary: {preset.primary_model}/{preset.primary_dataset}, "
          f"optimizer={preset.primary_optimizer}.  "
          f"Headline: {list(preset.headline_models)} x {list(preset.headline_datasets)}.")
    if lm:
        print("(language estimates use H100 seconds per training token measured in the published "
              "llm-h100 study; 'GPU time' is the single-GPU total. The real rate is printed live "
              "during `run`.)")
    else:
        print(f"(estimate uses the measured GPU throughput per worker at --workers {args.workers}; "
              f"CPU runs are far slower. The real rate is printed live during `run`.)")
    return 0


def _fmt(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


# --------------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------------
def _run_study(study, args, preset, gpus):
    """Run one study (resuming); return the run ids that failed."""
    workers = _concurrency(preset, args.workers, gpus)
    # What is still missing is decided before anything starts, by the test the resume uses
    # (CompletedRuns), so a dry run lists exactly what a real one would execute.
    done = CompletedRuns(study.configs)
    todo = [c for c in study.configs if c not in done]
    print(f"\n>>> study '{study.name}': {len(study.configs)} runs, "
          f"{len(study.configs) - len(todo)} already complete, {len(todo)} to run "
          f"(~{_fmt(S.estimate_seconds(todo, workers))}) -- {study.purpose}", flush=True)
    if todo:
        pending = collections.Counter(f"{c.optimizer} x {c.sam}" for c in todo)
        print("    to run: " + ", ".join(f"{k}: {n}" for k, n in sorted(pending.items())),
              flush=True)
    rows = _index_rows(study)
    if todo and len(todo) == len(study.configs) and rows and not _filters_active(args):
        # Recorded runs of which not one is planned here were made with other settings (another
        # device type, --fp32-lm-loss or --deterministic, another preset): running would add a
        # second experiment to the same index. A narrowed run may plan only new runs (new seeds).
        print(f"    [resume] WARNING: {_index(study)} holds {rows} runs, none of them planned "
              f"here -- they were made with other settings", flush=True)
        if not args.dry_run and not getattr(args, "allow_recompute", False):
            raise SystemExit("[resume] refusing to add a second experiment to this index; use a "
                             "fresh --out-dir, or pass --allow-recompute to run into it anyway")
    if args.dry_run:
        return []
    os.makedirs(study.out_dir, exist_ok=True)
    t0 = time.time()
    outcomes = run_configs(study.configs, workers=args.workers, gpus=gpus,
                           runs_per_gpu=_runs_per_gpu(preset, args.workers, gpus))
    dt = time.time() - t0
    failed = [rid for rid, code in outcomes if code != 0]
    if outcomes:
        # Throughput over the runs executed now; resumed (skipped) runs took no time.
        by_id = {c.run_id(): c for c in study.configs}
        rep = sum(by_id[rid].epochs * S.METHOD_COST.get(by_id[rid].sam, 1.0)
                  for rid, _ in outcomes if rid in by_id)
        print(f"    '{study.name}' done in {_fmt(dt)}  ({len(outcomes) - len(failed)}/"
              f"{len(outcomes)} ok, {rep / dt if dt else 0.0:.2f} run-epochs/s)", flush=True)
    else:
        print(f"    '{study.name}': nothing to run", flush=True)
    if failed:
        print(f"    [failed] {len(failed)} run(s) of '{study.name}' failed: "
              + ", ".join(failed[:5]) + (" ..." if len(failed) > 5 else ""), flush=True)
        if not args.keep_going:
            raise _Stop(study.name)
    return failed


def _index(study):
    return os.path.join(study.out_dir, "index.jsonl")


def _index_rows(study):
    if not os.path.exists(_index(study)):
        return 0
    with open(_index(study)) as f:
        return sum(1 for ln in f if ln.strip())


def _require_tuned(target, names, tuned, preset, args):
    """Refuse to run a method at its default hyperparameters because its search has no rows for
    it (missing index, failed or unfinished search), unless --allow-default-hparams."""
    missing = [n for n in names if n not in tuned
               and space_for(target, n, preset.domain).dims]
    if not missing:
        return
    msg = (f"no tuned {target} hyperparameters for {', '.join(missing)}: the "
           f"{'opt_search' if target == 'optimizer' else 'sam_search'} index has no completed "
           f"run for {'it' if len(missing) == 1 else 'them'}")
    if args.dry_run:
        print(f"[selection] note: {msg} (dry run: shown at default hyperparameters)")
    elif args.allow_default_hparams:
        print(f"[selection] WARNING: {msg}; running at the builder defaults "
              f"(--allow-default-hparams)")
    else:
        raise SystemExit(f"hpsearch: error: {msg}. Run the search first, or pass "
                         f"--allow-default-hparams to run at the builder defaults.")


def _require_complete(study, what, args):
    """Refuse to build on the winners of a search that has not finished: they are provisional,
    are not frozen, and can change when the remaining trials complete. ``--keep-going`` runs on
    them anyway, with a warning; a dry run only says so."""
    done = CompletedRuns(study.configs)
    missing = sum(1 for c in study.configs if c not in done)
    if not missing:
        return
    msg = (f"{what} would be taken from an unfinished search: {missing} of the "
           f"{len(study.configs)} '{study.name}' runs are not complete")
    if args.dry_run:
        print(f"[selection] note: {msg} (dry run: shown with the provisional winners)")
    elif args.keep_going:
        print(f"[selection] WARNING: {msg}; continuing on the provisional winners "
              f"(--keep-going), which are not frozen")
    else:
        raise SystemExit(f"hpsearch: error: {msg}. Run '{study.name}' to the end first, or pass "
                         f"--keep-going to build on the provisional winners.")


def cmd_run(args):
    """Run the studies. One results directory takes one launcher at a time (a dry run, which
    writes nothing, needs no lock)."""
    if args.dry_run:
        return _run(args)
    try:
        with launcher_lock(args.out_dir):
            return _run(args)
    except LauncherBusy as e:
        raise SystemExit(f"hpsearch: error: {e}") from None


def _run(args):
    preset = _apply_overrides(S.PRESETS[args.preset], args)
    device = _resolve_device(args.device, dry=args.dry_run)
    preset.common = {**preset.common, "device": device}
    out_root = args.out_dir
    # A narrowed run (--models/--optimizers/--sams/--seeds) builds subsets of the studies, so
    # it must never freeze a selection: a subset is not the study the selection is defined on.
    persist = not _filters_active(args) and not args.dry_run
    only = _only(args)
    figs_after = not args.no_figures
    gpus = _resolve_gpus(args, device)
    if args.gpus and not args.dry_run:
        # The caller demanded GPUs; refuse to start rather than silently flipping every config to
        # device=cpu (a CPU run is another experiment and stalls for days). This matters for
        # unattended relaunches that can land while the driver is wedged after an Xid/OOM.
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("[fatal] --gpus given but CUDA is unavailable; refusing to start "
                             "CPU runs that would not match the existing GPU results. Retry once "
                             "the driver is back.")
    if gpus:
        per = _runs_per_gpu(preset, args.workers, gpus)
        print(f"[gpus] spreading runs across devices {gpus} ({per} run(s) per GPU); resume is "
              f"on -- already-finished runs are skipped, nothing is recomputed")
    sel_cache = _load_selection(out_root, preset)
    t_start = time.time()
    failed: list = []

    def run(study):
        failed.extend(_run_study(study, args, preset, gpus))

    try:
        # 1. Optimizer LR sensitivity (clean 1-D curves) and the equal-budget optimizer Sobol
        #    search.
        if "lr_sensitivity" in only:
            run(S.study_lr_sensitivity(preset, _dir(out_root, "lr_sensitivity")))
        s_opt = S.study_opt_search(preset, _dir(out_root, "opt_search"))
        if "opt_search" in only:
            run(s_opt)

        # Tune the primary optimizer from the search, to anchor the SAM studies. Selections are
        # frozen to <out-dir>/selection.json once their source study is complete: re-selecting
        # on a relaunch from a since-grown index could change the argmax, silently rebuild every
        # downstream study with new configs, and mix two baselines in one index.
        if "base_opt_hp" in sel_cache:
            base_opt_hp = sel_cache["base_opt_hp"]
            print(f"\n[selection] primary optimizer '{preset.primary_optimizer}' "
                  f"(persisted): {base_opt_hp}")
            if (preset.primary_optimizer in preset.optimizers
                    and not _is_current(base_opt_hp, s_opt, "optimizer",
                                        preset.primary_optimizer, preset.domain)):
                # Every SAM study and headline run is built on this selection, so a changed
                # space for the primary optimizer invalidates the whole study, not one method.
                raise SystemExit(
                    f"[selection] the persisted '{preset.primary_optimizer}' selection is not "
                    f"among the current opt_search trials (its search space changed). Every SAM "
                    f"study depends on it; rerun the study into a fresh --out-dir instead.")
        else:
            # Only the sharpness studies and the headline are built on this selection.
            builds_on_it = bool({"rho_sensitivity", "sam_search", "headline"} & set(only))
            base_opt_hp = _select_primary(s_opt, preset, args, require_complete=builds_on_it)
            if persist:
                _persist_selection(out_root, "base_opt_hp", base_opt_hp, s_opt, preset)
            print(f"\n[selection] primary optimizer '{preset.primary_optimizer}' tuned to: "
                  f"{base_opt_hp}")

        # 2. The SAM studies, on the tuned primary optimizer. (The LR x rho interaction grid is a
        #    vision-only figure -- skipped for the LM domain, where a 2-D grid at fine-tuning
        #    cost is not worth it.)
        if "interaction" in only and preset.domain != "lm":
            run(S.study_interaction(preset, _dir(out_root, "interaction")))
        if "rho_sensitivity" in only:
            run(S.study_rho_sensitivity(preset, _dir(out_root, "rho_sensitivity"), base_opt_hp))
        s_sam = S.study_sam_search(preset, _dir(out_root, "sam_search"), base_opt_hp)
        if "sam_search" in only:
            run(s_sam)

        # 3. The tuned headline matrix: validation-selected optimizer x SAM hyperparameters.
        if "headline" in only:
            opt_tuned = _reconcile(out_root, sel_cache, "opt_tuned", s_opt, "optimizer",
                                   preset.optimizers, preset.domain, args.dry_run, persist,
                                   preset)
            sam_tuned = _reconcile(out_root, sel_cache, "sam_tuned", s_sam, "sam", preset.sams,
                                   preset.domain, args.dry_run, persist, preset)
            _require_tuned("optimizer", preset.optimizers, opt_tuned, preset, args)
            _require_tuned("sam", preset.sams, sam_tuned, preset, args)
            # A selection frozen earlier came from a complete search; one made now is only as
            # good as the search it reads. (Methods left at their defaults by
            # --allow-default-hparams take nothing from a search.)
            if "opt_tuned" not in sel_cache and any(opt_tuned.values()):
                _require_complete(s_opt, "the headline's optimizer settings", args)
            if "sam_tuned" not in sel_cache and any(sam_tuned.values()):
                _require_complete(s_sam, "the headline's sharpness settings", args)
            print(f"[selection] tuned SAM hyperparameters: "
                  f"{ {k: v for k, v in sam_tuned.items() if v} }")
            run(S.study_headline(preset, _dir(out_root, "headline"), opt_tuned, sam_tuned))
    except _Stop as e:
        print(f"\n=== stopped after study '{e}': {len(failed)} failed run(s). The studies after it "
              f"would build on its incomplete results. Fix the failures and re-run the same "
              f"command (completed runs are skipped), or pass --keep-going. ===")
        return 1

    if failed:
        print(f"\n=== studies finished in {_fmt(time.time() - t_start)} with {len(failed)} failed "
              f"run(s) (--keep-going); selections taken from incomplete studies were not frozen "
              f"===")
    else:
        print(f"\n=== all studies complete in {_fmt(time.time() - t_start)} ===")
    if figs_after and not args.dry_run:
        cmd_figures(args)
        cmd_tables(args)
    return 1 if failed else 0


def _dir(root, name):
    return S.study_dir(root, name)


def _select_primary(opt_study, preset, args, require_complete=True):
    """The primary optimizer's tuned hyperparameters from the optimizer search. Without completed
    runs this is an error (the SAM studies would silently anchor on a guess), unless the run is
    a dry run or --allow-default-hparams is given. With ``require_complete`` an unfinished search
    is refused too (:func:`_require_complete`); a launch that runs no study built on the
    selection passes False, since nothing it runs depends on the provisional winner."""
    # 3e-3 suits the tiny vision models; GPT-2 fine-tuning needs ~1e-4 (3e-3 diverges it).
    fallback = {"lr": 1e-4 if preset.domain == "lm" else 3e-3}
    tuned = _select(opt_study, "optimizer", [preset.primary_optimizer], preset.domain)
    got = tuned.get(preset.primary_optimizer)
    if got:
        if require_complete:
            _require_complete(opt_study, f"the '{preset.primary_optimizer}' settings that anchor "
                                         f"the SAM studies", args)
        return _jsonable(got)
    msg = (f"no completed '{preset.primary_optimizer}' runs in {_index(opt_study)} to tune the "
           f"primary optimizer on")
    if args.dry_run:
        print(f"[selection] note: {msg} (dry run: using the placeholder {fallback})")
    elif args.allow_default_hparams:
        print(f"[selection] WARNING: {msg}; anchoring the SAM studies on the fallback {fallback} "
              f"(--allow-default-hparams)")
    else:
        raise SystemExit(f"hpsearch: error: {msg}. Run the opt_search study first, or pass "
                         f"--allow-default-hparams to anchor on {fallback}.")
    return fallback


def _select(study, target, names, domain="vision"):
    """Validation-selected hyperparameters from a study's index (read-only, so a dry run shows
    the real selection too); ``{}`` when the index does not exist yet."""
    if not os.path.exists(_index(study)):
        return {}
    return S.select_tuned(_index(study), target, names, domain=domain,
                          where=_study_cell(study, target))


def _study_cell(study, target):
    """The task, and the fixed other axis, that a search study holds its methods on: the columns
    among model, dataset and (for a sharpness search) optimizer or (for an optimizer search)
    sharpness method on which all its configs agree. Selecting within it keeps runs that another
    preset or primary optimizer left in the same index out of the choice."""
    other = "optimizer" if target == "sam" else "sam"
    cell = {}
    for col in ("model", "dataset", other):
        values = {getattr(c, col) for c in study.configs}
        if len(values) == 1:
            cell[col] = values.pop()
    return cell


def _same_value(a, b, rel=1e-9):
    """Is a persisted hyperparameter value the same as a trial's?

    Selections reach selection.json through the index and pandas, whose JSON float parser can
    move the last digits, and lists can come back as tuples; anything closer than ``rel`` is the
    same searched value (the tolerance the resume uses)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k], rel) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y, rel) for x, y in zip(a, b))
    if (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and not isinstance(a, bool) and not isinstance(b, bool)):
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=0.0)
    return a == b


def _is_current(hp, study, target, name, domain):
    """Does a persisted selection still name one of the study's current trials for ``name``?

    It stops doing so when that method's search space changes: the trials it was chosen from are
    no longer in the plan, so the selection belongs to a superseded search."""
    if hp is None:
        return False
    dims = [p.name for p in space_for(target, name, domain).dims]
    if not dims:                                          # nothing searched, nothing to go stale
        return True
    attr = "optimizer_hparams" if target == "optimizer" else "sam_hparams"

    def names_trial(trial):
        return all(k in hp and k in trial and _same_value(hp[k], trial[k]) for k in dims)

    for c in study.configs:
        if getattr(c, target) != name:
            continue
        trial = getattr(c, attr)
        # A selection is read back from the index, which records the values a method ran with;
        # for SAF these can differ from the requested ones (sam.effective_hparams), and a
        # selection compared with the requested values alone would look stale on every launch.
        if names_trial(trial) or (target == "sam" and names_trial(effective_hparams(name, trial))):
            return True
    return False


def _reconcile(out_root, sel_cache, key, study, target, names, domain, dry, persist=True,
               preset=None):
    """The persisted selection ``key``, kept wherever it still names a current trial of
    ``study`` and re-selected, from the current trials alone, wherever it does not.

    A method whose search space changed is re-selected among its new trials only, so its old
    trials neither compete nor add to its budget, and the runs of the old search and of the
    headline built on its old selection move to <out-dir>/superseded/, so tables, figures and
    later selections see only the current search. Every selection still current is reused as it
    is, so its downstream configs, and with them the resume, are unaffected. A method the frozen
    selection does not cover is left out, for ``_require_tuned`` to refuse (or, with
    --allow-default-hparams, to run at its defaults). A dry run reports what it would re-select
    and move and changes nothing; a narrowed run (``persist`` off), which never freezes a
    selection, refuses to re-select."""
    persisted = sel_cache.get(key)
    if persisted is None:                                  # first selection for this out-dir
        tuned = _jsonable(_select(study, target, names, domain))
        if persist:
            _persist_selection(out_root, key, tuned, study, preset)
        return tuned
    tuned = dict(persisted)
    stale = [n for n in names
             if n in tuned and not _is_current(tuned[n], study, target, n, domain)]
    if not stale:
        print(f"[selection] reusing the persisted {key}")
        return tuned
    current = [c for c in study.configs if getattr(c, target) in stale]
    done = CompletedRuns(current)
    # The recorded runs of the current trials, matched by experiment as the resume matches them,
    # so a current trial recorded under another run id is neither superseded nor left out.
    current_ids = done.run_ids(current)
    unfinished = sum(1 for c in current if c not in done)
    headline_dir = _dir(out_root, "headline")

    def old_trial(n):
        return lambda r: r.get(target) == n and r.get("run_id") not in current_ids

    def old_headline(n, old):
        return lambda r: r.get(target) == n and _row_has(r, target, old)

    for n in stale:
        old = tuned.get(n)
        print(f"[selection] '{n}': the persisted {old} is not among the current {study.name} "
              f"trials (its search space changed); it is re-selected from those trials alone")
        print(f"    superseded runs to move to {_dir(out_root, 'superseded')}: "
              f"{_supersede(out_root, study.out_dir, old_trial(n), dry=True)} from {study.name}, "
              f"{_supersede(out_root, headline_dir, old_headline(n, old), dry=True)} from headline")
    if not dry and not persist:
        raise SystemExit(f"[selection] {', '.join(stale)} must be re-selected, which a narrowed "
                         f"run (--models/--optimizers/--sams/--seeds) never does; run the full "
                         f"preset first")
    if unfinished:
        if dry:
            print(f"[selection] (dry run) {unfinished} of the current {study.name} trials for "
                  f"{', '.join(stale)} have not finished; their headline runs are shown at the "
                  f"builder defaults")
            return {k: v for k, v in tuned.items() if k not in stale}
        raise SystemExit(f"[selection] {unfinished} of the current {study.name} trials for "
                         f"{', '.join(stale)} have not finished; run '{study.name}' before the "
                         f"headline.")
    fresh = _jsonable(S.select_tuned(_index(study), target, stale, domain=domain,
                                     run_ids=current_ids, where=_study_cell(study, target)))
    missing = [n for n in stale if n not in fresh]
    if missing:
        raise SystemExit(f"[selection] no completed current trial for {', '.join(missing)} in "
                         f"{study.name}")
    if dry:
        print(f"[selection] (dry run) would re-select {fresh}; nothing is moved or written")
        return {**tuned, **fresh}
    log = []
    for n in stale:
        old = tuned.get(n)
        moved = {study.name: _supersede(out_root, study.out_dir, old_trial(n)),
                 "headline": _supersede(out_root, headline_dir, old_headline(n, old))}
        log.append(dict(target=target, name=n, superseded=old, selected=fresh[n], moved=moved,
                        when=time.strftime("%Y-%m-%d %H:%M:%S")))
        tuned[n] = fresh[n]
        print(f"[selection] '{n}' re-selected: {fresh[n]} (moved {moved})")
    sel = _load_selection(out_root)
    sel[key] = tuned
    sel["superseded"] = sel.get("superseded", []) + log
    _record(sel, key, study, preset)
    _write_selection(out_root, sel)
    return tuned


def _row_has(row, target, hp):
    """Was this index row run with the hyperparameters ``hp`` on ``target``?"""
    return bool(hp) and all(_same_value(row.get(f"{target}.{k}"), v) for k, v in hp.items())


def _supersede(out_root, study_dir, match, dry=False):
    """Move the rows of ``study_dir``'s index that ``match``, with their per-run files, to
    <out_root>/superseded/<study>/. Returns how many rows matched.

    The rows are appended to the superseded index before the source index is rewritten (in one
    atomic replace), and a row already there is not appended twice, so an interrupted move can
    simply be repeated."""
    src = os.path.join(study_dir, "index.jsonl")
    if not os.path.exists(src):
        return 0
    with open(src) as f:
        lines = [ln for ln in f if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    hit = [i for i, r in enumerate(rows) if match(r)]
    if dry or not hit:
        return len(hit)
    dst = _dir(_dir(out_root, "superseded"), os.path.basename(study_dir.rstrip("/\\")))
    os.makedirs(dst, exist_ok=True)
    dst_index = os.path.join(dst, "index.jsonl")
    have = set()
    if os.path.exists(dst_index):
        with open(dst_index) as f:
            have = {json.loads(ln).get("run_id") for ln in f if ln.strip()}
    with open(dst_index, "a") as f:
        for i in hit:
            if rows[i].get("run_id") not in have:
                f.write(lines[i] if lines[i].endswith("\n") else lines[i] + "\n")
    for i in hit:
        rid = rows[i].get("run_id")
        for ext in (".json", ".jsonl"):
            p = os.path.join(study_dir, f"{rid}{ext}")
            if rid and os.path.exists(p):
                os.replace(p, os.path.join(dst, f"{rid}{ext}"))
    tmp = src + ".tmp"
    keep = set(range(len(lines))) - set(hit)
    with open(tmp, "w") as f:
        f.writelines(lines[i] if lines[i].endswith("\n") else lines[i] + "\n"
                     for i in sorted(keep))
    os.replace(tmp, src)
    return len(hit)


def _selection_path(out_root):
    return os.path.join(out_root, "selection.json")


def _load_selection(out_root, preset=None):
    """The frozen selections of ``out_root`` (``{}`` if none). A file written for another preset
    is refused: reusing it would build this preset's studies from another study's tuning. A file
    from before selections recorded their preset is accepted with a note."""
    p = _selection_path(out_root)
    if not os.path.exists(p):
        return {}
    try:
        with open(p) as f:
            sel = json.load(f)
    except Exception:
        print(f"[selection] WARNING: unreadable {p}; re-selecting from the indexes")
        return {}
    if preset is not None:
        made_by = sel.get("preset")
        if made_by is None:
            print(f"[selection] note: {p} predates selection files that record their preset; "
                  f"assuming it belongs to preset '{preset.name}'")
        elif made_by != preset.name:
            raise SystemExit(
                f"hpsearch: error: {p} holds the selections of preset '{made_by}', not "
                f"'{preset.name}'. Use --preset {made_by}, another --out-dir, or remove the file "
                f"to select afresh.")
    return sel


def _persist_selection(out_root, key, value, study, preset):
    """Freeze a selection once its source study is fully complete (every config in the index),
    recording the preset and the study it came from."""
    if not _study_complete(study):
        return
    sel = _load_selection(out_root)
    sel[key] = value
    _record(sel, key, study, preset)
    _write_selection(out_root, sel)


def _record(sel, key, study, preset):
    """Note in ``sel`` the preset and the study the selection ``key`` came from."""
    if preset is not None:
        sel.setdefault("preset", preset.name)
    sel.setdefault("provenance", {})[key] = {"study": study.name, "runs": len(study.configs),
                                             "index": _index(study)}


def _write_selection(out_root, sel):
    p = _selection_path(out_root)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sel, f, indent=2)
    os.replace(tmp, p)


def _study_complete(study):
    done = CompletedRuns(study.configs)
    return all(c in done for c in study.configs)


def _jsonable(obj):
    """Round-trip through JSON so persisted and freshly-computed selections are identical
    (numpy scalars become plain Python types and the downstream configs never depend on
    which path produced the selection)."""
    return json.loads(json.dumps(
        obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------
def cmd_figures(args):
    from optframework import analysis as A
    from optframework import plots

    preset = S.PRESETS[args.preset]
    out_root = args.out_dir
    fig_dir = os.path.join(out_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    made = []
    for study in S.build_plan(preset, out_root):
        idx = _index(study)
        if not os.path.exists(idx):
            continue
        df = A.load(idx)
        for fn_name, kwargs in study.figures:
            fn = getattr(plots, fn_name)
            out = os.path.join(fig_dir, _fig_name(study.name, fn_name, kwargs))
            try:
                path = fn(df, out=out, **kwargs)
            except Exception as e:  # one bad figure must not sink the rest
                print(f"    [skip] {fn_name} {kwargs}: {type(e).__name__}: {e}")
                continue
            if path:
                made.append(path)
                print(f"    [fig] {os.path.relpath(path, out_root)}")
    print(f"\n=== {len(made)} figures written to {fig_dir} ===")
    return 0


def _fig_name(study, fn, kwargs):
    bits = [str(kwargs[k]) for k in ("name", "by", "model", "dataset", "optimizer", "sam")
            if k in kwargs and kwargs[k] is not None]
    suffix = ("__" + "_".join(bits)) if bits else ""
    return f"{study}__{fn}{suffix}"


# --------------------------------------------------------------------------------------------
# tables (paper-ready CSV + markdown)
# --------------------------------------------------------------------------------------------
def cmd_tables(args):
    """Write the headline results, the selected hyperparameters and the rankings as CSV +
    markdown -- the numbers behind the figures, ready to drop into a manuscript."""
    import numpy as np

    from optframework import analysis as A

    preset = S.PRESETS[args.preset]
    out_root = args.out_dir
    tdir = os.path.join(out_root, "tables")
    os.makedirs(tdir, exist_ok=True)
    made = []
    # The LM headline reports perplexity (lower is better, raw values); vision reports accuracy (%).
    lm = getattr(preset, "domain", "vision") == "lm"
    metric = "test_ppl_at_best_val" if lm else "test_acc_at_best_val"
    scale = 1.0 if lm else 100.0
    unit = "perplexity" if lm else "accuracy"

    # 1. Tuned headline matrix: the reported metric (val-selected) with a 95% Student-t CI over
    #    seeds. Perplexities print three decimals: tuned cells differ by as little as 0.05%, and
    #    one decimal printed the best and runner-up cell of most columns identically.
    hidx = os.path.join(out_root, "headline", "index.jsonl")
    if os.path.exists(hidx):
        best = A.select_best(A.load(hidx), report_metric=metric)
        if "n_configs" in best.columns and (best["n_configs"] > 1).any():
            # A headline cell should hold one configuration, the search winner. More than one
            # means a superseded run was left in the index, and select_best would quietly pick
            # between them on validation -- a second selection the protocol does not have.
            many = best[best["n_configs"] > 1]
            print(f"    [tables] WARNING: {len(many)} headline cell(s) hold more than one "
                  f"configuration, e.g. {many.iloc[0][['sam', 'optimizer', 'model']].to_dict()}")
        best = best.assign(value=best[f"{metric}_mean"], ci=best["ci_hi"] - best["ci_lo"])
        cols = [c for c in ["sam", "optimizer", "model", "dataset", f"{metric}_mean",
                            "ci_lo", "ci_hi", "best_val_acc_sel", "n_seeds", "n_runs"]
                if c in best.columns]
        best[cols].to_csv(os.path.join(tdir, "headline_tuned.csv"), index=False)
        made.append("headline_tuned.csv")
        prec = 3 if lm else 1
        with open(os.path.join(tdir, "headline_tuned.md"), "w") as f:
            f.write(f"# Tuned test {unit} (validation-selected), mean [95% CI over seeds, "
                    f"Student t]\n\n")
            diverged = False
            for (model, dataset), g in best.groupby([c for c in ["model", "dataset"]
                                                     if c in best.columns]):
                f.write(f"\n## {model} / {dataset}\n\n")
                piv = g.pivot_table(index="sam", columns="optimizer", values="value")
                lo = g.pivot_table(index="sam", columns="optimizer", values="ci_lo")
                hi = g.pivot_table(index="sam", columns="optimizer", values="ci_hi")
                lost = g.assign(lost=g["n_runs"] - g["n_seeds"]).pivot_table(
                    index="sam", columns="optimizer", values="lost") if "n_runs" in g else None
                opts = list(piv.columns)
                f.write("| sam | " + " | ".join(opts) + " |\n")
                f.write("|" + "---|" * (len(opts) + 1) + "\n")
                for sam in piv.index:
                    cells = []
                    for o in opts:
                        if not np.isfinite(piv.loc[sam, o]):
                            cells.append("-")
                            continue
                        mark = ""
                        if lost is not None and lost.loc[sam, o] > 0:
                            mark, diverged = "†" * int(lost.loc[sam, o]), True
                        cells.append(f"{scale*piv.loc[sam,o]:.{prec}f}{mark} "
                                     f"[{scale*lo.loc[sam,o]:.{prec}f},{scale*hi.loc[sam,o]:.{prec}f}]")
                    f.write(f"| {sam} | " + " | ".join(cells) + " |\n")
            if diverged:
                f.write("\nEach † marks one diverged seed (non-finite metric), left out of the "
                        "cell's mean and interval; `n_seeds` and `n_runs` in headline_tuned.csv "
                        "give the counts.\n")
        made.append("headline_tuned.md")

    # 2. The validation-selected hyperparameters actually used (the tuning outcome).
    rows = []
    for kind, study, names in (("optimizer", "opt_search", preset.optimizers),
                               ("sam", "sam_search", preset.sams)):
        idx = os.path.join(out_root, study, "index.jsonl")
        if not os.path.exists(idx):
            continue
        try:
            tuned = S.select_tuned(idx, kind, names, domain=getattr(preset, "domain", "vision"))
        except ValueError as e:      # a method held in several cells: no single winner to list
            print(f"    [tables] WARNING: tuned {kind} hyperparameters not tabulated: {e}")
            continue
        for name, hp in tuned.items():
            rows.append(dict(kind=kind, name=name,
                             hyperparameters="; ".join(f"{k}={v}" for k, v in hp.items())))
    if rows:
        import pandas as pd

        pd.DataFrame(rows).to_csv(os.path.join(tdir, "tuned_hyperparameters.csv"), index=False)
        made.append("tuned_hyperparameters.csv")

    # 3. Aggregate rankings (mean rank across groups of comparable cells, with a bootstrap CI;
    #    analysis.rank_table, the same computation as the manuscript's rank table).
    if os.path.exists(hidx):
        best = A.select_best(A.load(hidx), report_metric=metric)
        rk_rows = []
        for by, cell in [("sam", ["model", "dataset", "optimizer"]),
                         ("optimizer", ["model", "dataset", "sam"])]:
            for name, (mr, lo, hi, n) in A.rank_table(best, by, cell, metric, lm).items():
                rk_rows.append(dict(kind=by, name=name, mean_rank=round(mr, 3),
                                    rank_ci_lo=round(lo, 3), rank_ci_hi=round(hi, 3), n_cells=n))
        if rk_rows:
            import pandas as pd

            pd.DataFrame(rk_rows).sort_values(["kind", "mean_rank", "name"], kind="mergesort").to_csv(
                os.path.join(tdir, "rankings.csv"), index=False)
            made.append("rankings.csv")

    for m in made:
        print(f"    [table] {os.path.relpath(os.path.join(tdir, m), out_root)}")
    print(f"\n=== {len(made)} tables written to {tdir} ===")
    return 0


def cmd_all(args):
    return cmd_run(args)


# --------------------------------------------------------------------------------------------
def main(argv=None):
    fmt = argparse.ArgumentDefaultsHelpFormatter
    p = argparse.ArgumentParser(
        description="Systematic hyperparameter search: plan, run (resumable), figures, tables.",
        formatter_class=fmt)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="{plan,run,figures,tables,all}")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--preset", default="publication", choices=sorted(S.PRESETS),
                        help="study scale (see HPSEARCH.md section 7)")
    common.add_argument("--out-dir", default=None,
                        help="results directory (default: ./runs/<preset>; the committed "
                             "results are ./results and ./results_llm_h100)")

    shape = argparse.ArgumentParser(add_help=False)
    shape.add_argument("--workers", type=int, default=12,
                       help="concurrent runs (a language study runs one per GPU)")
    shape.add_argument("--gpus", default=None,
                       help="comma-separated GPU ids to spread runs across (default: all visible)")
    shape.add_argument("--device", default=None,
                       help="device for every run (default: cuda when available, else cpu)")
    shape.add_argument("--download", action="store_true", default=False,
                       help="download missing datasets on first use")
    shape.add_argument("--only", default=None,
                       help=f"comma-separated studies to run (of {','.join(STUDY_NAMES)})")
    shape.add_argument("--models", default=None,
                       help="comma-separated subset of the preset's headline models")
    shape.add_argument("--optimizers", default=None,
                       help="comma-separated subset of the preset's optimizers")
    shape.add_argument("--sams", default=None,
                       help="comma-separated subset of the preset's sharpness methods")
    shape.add_argument("--seeds", default=None,
                       help="comma-separated seeds of the final (headline) runs, replacing the "
                            "preset's")
    shape.add_argument("--fp32-lm-loss", dest="fp32_lm_loss", action="store_true",
                       default=False,
                       help="language models: loss and probes from float32 logits (new "
                            "experiments: use a fresh --out-dir)")
    shape.add_argument("--deterministic", action="store_true", default=False,
                       help="deterministic kernels (slower; new experiments: use a fresh "
                            "--out-dir)")

    running = argparse.ArgumentParser(add_help=False)
    running.add_argument("--no-figures", action="store_true", default=False,
                         help="do not rebuild figures and tables after the run")
    running.add_argument("--dry-run", action="store_true", default=False,
                         help="list each study and how many of its runs are complete; train "
                              "nothing, write nothing")
    running.add_argument("--keep-going", action="store_true", default=False,
                         help="continue past a study with failed runs (its selections are then "
                              "provisional and not frozen)")
    running.add_argument("--allow-default-hparams", action="store_true", default=False,
                         help="run a method at its builder defaults when its search has no "
                              "completed runs (otherwise an error)")
    running.add_argument("--allow-recompute", action="store_true", default=False,
                         help="run into a study whose recorded runs match none of the plan "
                              "(otherwise an error)")

    sub.add_parser("plan", parents=[common, shape], formatter_class=fmt,
                   help="list the studies, run counts and estimated time; trains nothing")
    sub.add_parser("run", parents=[common, shape, running], formatter_class=fmt,
                   help="run every study (completed runs are skipped), then figures and tables")
    sub.add_parser("all", parents=[common, shape, running], formatter_class=fmt,
                   help="the same as run")
    sub.add_parser("figures", parents=[common], formatter_class=fmt,
                   help="rebuild the figures from the study indexes")
    sub.add_parser("tables", parents=[common], formatter_class=fmt,
                   help="rebuild the tables from the study indexes")
    args = p.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = os.path.join(".", "runs", args.preset)
    return {"plan": cmd_plan, "run": cmd_run, "figures": cmd_figures, "tables": cmd_tables,
            "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
