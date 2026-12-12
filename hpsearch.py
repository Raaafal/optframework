"""Driver for the systematic hyperparameter search.

A single entry point that runs the whole, reproducible study plan -- the searches *and* the
publication figures -- with the scale set by a named preset.

    python hpsearch.py plan     --preset publication            # print the plan + time estimate
    python hpsearch.py run      --preset publication --workers 12
    python hpsearch.py figures  --preset publication            # (re)build figures from results
    python hpsearch.py all      --preset quick                  # run + figures, smoke scale

``run`` executes the studies in dependency order, selecting each method's hyperparameters on the
validation split of the relevant search before they are reused downstream (so the headline matrix
is tuned, not guessed). Every study writes to ``<out-dir>/<study>/index.jsonl``; figures land in
``<out-dir>/figures``. Re-running is cheap: a finished study can be skipped with ``--only`` and the
figures rebuilt from the existing indices at any time.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import time

import json

from optframework import studies as S
from optframework.search import _completed_run_ids, run_configs, space_for


def _resolve_device(name):
    import torch

    return name or ("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_gpus(args):
    """Device ids to spread runs across: explicit --gpus, else every visible GPU (None for 0/1)."""
    if args.gpus:
        return [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    import torch

    if (args.device or "cuda").startswith("cuda") and torch.cuda.is_available():
        n = torch.cuda.device_count()
        return list(range(n)) if n > 1 else None
    return None


def _apply_overrides(preset, args):
    if args.device:
        preset.common = {**preset.common, "device": args.device}
    if args.download:
        if getattr(preset, "domain", "vision") == "lm":
            # The language corpus is fetched on first use whatever this flag says
            # (text_data.prepare_lm_corpus), while the flag itself is hashed into every run_id:
            # honouring it would make every committed language run look unfinished.
            print("[download] ignored for a language preset: WikiText-103 is fetched on first use")
        else:
            preset.common = {**preset.common, "download": True}
    return preset


# --------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------
def cmd_plan(args):
    preset = _apply_overrides(S.PRESETS[args.preset], args)
    studies = S.build_plan(preset, args.out_dir)
    gpus = _resolve_gpus(args)
    eff = min(args.workers, len(gpus)) if gpus else args.workers   # LM concurrency is the GPU count
    summary = S.summarize_plan(studies, eff)
    print(f"\n=== Hyperparameter-search plan: preset='{preset.name}', workers={args.workers} ===")
    print(f"{'study':<18}{'runs':>7}{'run-epochs':>13}{'est. time':>13}   purpose")
    print("-" * 86)
    for r in summary["rows"]:
        print(f"{r['study']:<18}{r['runs']:>7}{r['run_epochs']:>13}"
              f"{_fmt(r['est_seconds']):>13}   {r['purpose']}")
    print("-" * 86)
    print(f"{'TOTAL':<18}{summary['total_runs']:>7}"
          f"{sum(r['run_epochs'] for r in summary['rows']):>13}"
          f"{_fmt(summary['total_seconds']):>13}")
    print(f"\nSeeds: search={list(preset.seeds_search)}, final={list(preset.seeds_final)}.  "
          f"Epochs: search={preset.epochs_search}, final={preset.epochs_final}.")
    print(f"Primary: {preset.primary_model}/{preset.primary_dataset}, "
          f"optimizer={preset.primary_optimizer}.  "
          f"Headline: {list(preset.headline_models)} x {list(preset.headline_datasets)}.")
    print("(estimate uses the measured per-worker throughput; the real rate is printed live "
          "during `run`.)")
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
def _run_study(study, workers, dry, gpus=None, allow_recompute=False):
    os.makedirs(study.out_dir, exist_ok=True)
    eff = min(workers, len(gpus)) if gpus else workers   # LM concurrency is the GPU count
    # Which runs are still missing is decided here, before anything starts, by the same run-id
    # test the resume uses -- so a dry run shows exactly what a real one would execute.
    done = _completed_run_ids(study.configs)
    todo = [c for c in study.configs if c.run_id() not in done]
    print(f"\n>>> study '{study.name}': {len(study.configs)} runs, "
          f"{len(study.configs) - len(todo)} already complete, {len(todo)} to run "
          f"(~{_fmt(S.estimate_seconds(todo, eff))}) -- {study.purpose}", flush=True)
    if todo:
        pending = collections.Counter(f"{c.optimizer} x {c.sam}" for c in todo)
        print("    to run: " + ", ".join(f"{k}: {n}" for k, n in sorted(pending.items())),
              flush=True)
    if todo and len(todo) == len(study.configs) and _index_rows(study):
        # A study with recorded runs of which not one is planned here was almost always launched
        # differently from the run that wrote it (the out-dir spelling, --download and --device
        # all enter the run_id): running would recompute it and append duplicate rows that the
        # aggregation cannot tell from the originals.
        print(f"    [resume] WARNING: {_index(study)} holds {_index_rows(study)} runs, none of "
              f"them planned here -- the launch flags differ from the original ones", flush=True)
        if not dry and not allow_recompute:
            raise SystemExit("[resume] refusing to append duplicates; use a fresh --out-dir, "
                             "or pass --allow-recompute to run into this one anyway")
    if dry:
        return 0.0, []
    t0 = time.time()
    outcomes = run_configs(study.configs, workers=workers, gpus=gpus)
    dt = time.time() - t0
    ok = sum(1 for _, c in outcomes if c == 0)
    rep = sum(c.epochs * S.METHOD_COST.get(c.sam, 1.0) for c in todo)
    rate = rep / dt if dt else 0.0
    print(f"    '{study.name}' done in {_fmt(dt)}  ({ok}/{len(outcomes)} ok, "
          f"{rate:.2f} run-epochs/s)", flush=True)
    return dt, outcomes


def _index(study):
    return os.path.join(study.out_dir, "index.jsonl")


def _index_rows(study):
    if not os.path.exists(_index(study)):
        return 0
    with open(_index(study)) as f:
        return sum(1 for ln in f if ln.strip())


def cmd_run(args):
    preset = _apply_overrides(S.PRESETS[args.preset], args)
    preset.common = {**preset.common, "device": _resolve_device(args.device)}
    out_root = args.out_dir
    only = set(args.only.split(",")) if args.only else None
    figs_after = not args.no_figures
    gpus = _resolve_gpus(args)
    if args.gpus:
        # The caller demanded GPUs; refuse to start rather than silently flipping every config to
        # device=cpu (which changes every run_id, voids resume, and stalls for days). This matters
        # for unattended relaunches that can land while the driver is wedged after an Xid/OOM.
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("[fatal] --gpus given but CUDA is unavailable; refusing to start "
                             "CPU runs that would not match the existing GPU results. Retry once "
                             "the driver is back.")
    if gpus is None and preset.domain == "lm" and preset.common["device"].startswith("cuda"):
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() == 1:
            # On one GPU _resolve_gpus leaves the device shared, which suits the tiny vision
            # models; --workers GPT-2 fine-tunes at once would run it out of memory.
            gpus = [0]
    if gpus:
        print(f"[gpus] spreading runs across devices {gpus} (one run per GPU); resume is on -- "
              f"already-finished runs are skipped, nothing is recomputed")
    t_start = time.time()

    def want(name):
        return only is None or name in only

    # 1. Optimizer LR sensitivity (clean 1-D curves) and the equal-budget optimizer Sobol search.
    if want("lr_sensitivity"):
        _run_study(S.study_lr_sensitivity(preset, _dir(out_root, "lr_sensitivity")),
                   args.workers, args.dry_run, gpus, args.allow_recompute)
    s_opt = S.study_opt_search(preset, _dir(out_root, "opt_search"))
    if want("opt_search"):
        _run_study(s_opt, args.workers, args.dry_run, gpus, args.allow_recompute)

    # Tune the primary optimizer from the search, to anchor the SAM studies. Selections are
    # frozen to <out-dir>/selection.json once their source study is complete: re-selecting on a
    # relaunch from a since-grown index could change the argmax, silently rebuild every
    # downstream study with new run_ids (voiding resume), and mix two baselines in one index.
    sel_cache = _load_selection(out_root)
    if "base_opt_hp" in sel_cache:
        base_opt_hp = sel_cache["base_opt_hp"]
        print(f"\n[selection] primary optimizer '{preset.primary_optimizer}' "
              f"(persisted): {base_opt_hp}")
        if not _is_current(base_opt_hp, s_opt, "optimizer", preset.primary_optimizer,
                           preset.domain):
            # Every SAM study and headline run is built on this selection, so a changed space
            # for the primary optimizer invalidates the whole study rather than one method.
            raise SystemExit(
                f"[selection] the persisted '{preset.primary_optimizer}' selection is not among "
                f"the current opt_search trials (its search space changed). Every SAM study "
                f"depends on it; rerun the study into a fresh --out-dir instead.")
    else:
        base_opt_hp = _jsonable(_select_primary(s_opt, preset, args.dry_run))
        _persist_selection(out_root, "base_opt_hp", base_opt_hp, s_opt, args.dry_run)
        print(f"\n[selection] primary optimizer '{preset.primary_optimizer}' tuned to: "
              f"{base_opt_hp}")

    # 2. The SAM studies, on the tuned primary optimizer. (The LR x rho interaction grid is a
    #    vision-only figure -- skipped for the LM domain, where a 2-D grid at fine-tuning cost is
    #    not worth it.)
    if want("interaction") and preset.domain != "lm":
        _run_study(S.study_interaction(preset, _dir(out_root, "interaction")),
                   args.workers, args.dry_run, gpus, args.allow_recompute)
    if want("rho_sensitivity"):
        _run_study(S.study_rho_sensitivity(preset, _dir(out_root, "rho_sensitivity"), base_opt_hp),
                   args.workers, args.dry_run, gpus, args.allow_recompute)
    s_sam = S.study_sam_search(preset, _dir(out_root, "sam_search"), base_opt_hp)
    if want("sam_search"):
        _run_study(s_sam, args.workers, args.dry_run, gpus, args.allow_recompute)

    # 3. The tuned headline matrix: validation-selected optimizer x SAM hyperparameters.
    if want("headline"):
        opt_tuned = _reconcile(out_root, sel_cache, "opt_tuned", s_opt, "optimizer",
                               preset.optimizers, preset.domain, args.dry_run)
        sam_tuned = _reconcile(out_root, sel_cache, "sam_tuned", s_sam, "sam",
                               preset.sams, preset.domain, args.dry_run)
        print(f"[selection] tuned SAM hyperparameters: "
              f"{ {k: v for k, v in sam_tuned.items() if v} }")
        _run_study(S.study_headline(preset, _dir(out_root, "headline"), opt_tuned, sam_tuned),
                   args.workers, args.dry_run, gpus, args.allow_recompute)

    print(f"\n=== all studies complete in {_fmt(time.time() - t_start)} ===")
    if figs_after and not args.dry_run:
        cmd_figures(args)
        cmd_tables(args)
    return 0


def _dir(root, name):
    return S.study_dir(root, name)


def _select_primary(opt_study, preset, dry):
    # 3e-3 suits the tiny vision models; GPT-2 fine-tuning needs ~1e-4 (3e-3 diverges it).
    domain = getattr(preset, "domain", "vision")
    fallback = {"lr": 1e-4 if domain == "lm" else 3e-3}
    if dry or not os.path.exists(_index(opt_study)):
        return fallback
    tuned = S.select_tuned(_index(opt_study), "optimizer", [preset.primary_optimizer],
                           domain=domain)
    got = tuned.get(preset.primary_optimizer)
    if not got:
        print(f"[selection] WARNING: no completed '{preset.primary_optimizer}' runs in "
              f"{_index(opt_study)}; anchoring the SAM studies on the fallback {fallback}")
        return fallback
    return got


def _select(study, target, names, dry, domain="vision"):
    if dry or not os.path.exists(_index(study)):
        return {}
    return S.select_tuned(_index(study), target, names, domain=domain)


def _same_value(a, b, rel=1e-9):
    """Is a persisted hyperparameter value the same as a trial's?

    Selections reach selection.json through the index and pandas, whose JSON float parser can
    move the last digits, and lists can come back as tuples; anything closer than ``rel`` is the
    same searched value."""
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
    attr = "optimizer_hparams" if target == "optimizer" else "sam_hparams"
    return any(all(k in hp and k in getattr(c, attr) and _same_value(hp[k], getattr(c, attr)[k])
                   for k in dims)
               for c in study.configs if getattr(c, target) == name)


def _reconcile(out_root, sel_cache, key, study, target, names, domain, dry):
    """The persisted selection ``key``, kept wherever it still names a current trial of ``study``
    and re-selected, from the current trials alone, wherever it does not.

    A method whose search space changed is re-selected among its new trials only, so its old
    trials neither compete nor add to its budget, and the runs of the old search and of the
    headline built on its old selection move to <out-dir>/superseded/, so tables, figures and
    later selections see only the current search. Every selection still current is reused as it
    is, so its downstream run_ids, and with them the resume, are unaffected."""
    persisted = sel_cache.get(key)
    if persisted is None:                                  # first selection for this out-dir
        tuned = _jsonable(_select(study, target, names, dry, domain))
        _persist_selection(out_root, key, tuned, study, dry)
        return tuned
    tuned = dict(persisted)
    stale = [n for n in names if not _is_current(tuned.get(n), study, target, n, domain)]
    if not stale:
        print(f"[selection] reusing the persisted {key}")
        return tuned
    current = [c for c in study.configs if getattr(c, target) in stale]
    current_ids = {c.run_id() for c in current}
    unfinished = len(current_ids - _completed_run_ids(current))
    headline_dir = _dir(out_root, "headline")
    for n in stale:
        old = tuned.get(n)
        print(f"[selection] '{n}': the persisted {old} is not among the current {study.name} "
              f"trials (its search space changed); it is re-selected from those trials alone")
        moved = (_supersede(out_root, study.out_dir, dry=True,
                            match=lambda r, n=n: r.get(target) == n
                            and r.get("run_id") not in current_ids),
                 _supersede(out_root, headline_dir, dry=True,
                            match=lambda r, n=n, old=old: r.get(target) == n
                            and _row_has(r, target, old)))
        print(f"    superseded runs to move to {_dir(out_root, 'superseded')}: "
              f"{moved[0]} from {study.name}, {moved[1]} from headline")
    if dry:
        # The headline built below shows the stale methods' runs as pending, as a real run would.
        return {k: v for k, v in tuned.items() if k not in stale}
    if unfinished:
        raise SystemExit(f"[selection] {unfinished} of the current {study.name} trials for "
                         f"{stale} have not finished; run '{study.name}' before the headline.")
    fresh = _jsonable(S.select_tuned(_index(study), target, stale, domain=domain,
                                     run_ids=current_ids))
    log = []
    for n in stale:
        if n not in fresh:
            raise SystemExit(f"[selection] no completed current trial for '{n}' in {study.name}")
        old = tuned.get(n)
        moved = {study.name: _supersede(out_root, study.out_dir,
                                        match=lambda r, n=n: r.get(target) == n
                                        and r.get("run_id") not in current_ids),
                 "headline": _supersede(out_root, headline_dir,
                                        match=lambda r, n=n, old=old: r.get(target) == n
                                        and _row_has(r, target, old))}
        log.append(dict(target=target, name=n, superseded=old, selected=fresh[n], moved=moved,
                        when=time.strftime("%Y-%m-%d %H:%M:%S")))
        tuned[n] = fresh[n]
        print(f"[selection] '{n}' re-selected: {fresh[n]} (moved {moved})")
    sel = _load_selection(out_root)
    sel[key] = tuned
    sel["superseded"] = sel.get("superseded", []) + log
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


def _load_selection(out_root):
    p = _selection_path(out_root)
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            print(f"[selection] WARNING: unreadable {p}; re-selecting from the indexes")
    return {}


def _persist_selection(out_root, key, value, study, dry):
    """Freeze a selection once its source study is fully complete (every config in the index)."""
    if dry or not _study_complete(study):
        return
    sel = _load_selection(out_root)
    sel[key] = value
    _write_selection(out_root, sel)


def _write_selection(out_root, sel):
    p = _selection_path(out_root)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sel, f, indent=2)
    os.replace(tmp, p)


def _study_complete(study):
    done = _completed_run_ids(study.configs)
    return all(c.run_id() in done for c in study.configs)


def _jsonable(obj):
    """Round-trip through JSON so persisted and freshly-computed selections are identical
    (numpy scalars become plain Python types and the downstream run_id hashes never depend on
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

    # 1. Tuned headline matrix: the reported metric (val-selected) with a 95% bootstrap CI.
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
                            "ci_lo", "ci_hi", "best_val_acc_sel", "n_seeds"] if c in best.columns]
        best[cols].to_csv(os.path.join(tdir, "headline_tuned.csv"), index=False)
        made.append("headline_tuned.csv")
        with open(os.path.join(tdir, "headline_tuned.md"), "w") as f:
            f.write(f"# Tuned test {unit} (validation-selected), mean [95% bootstrap CI]\n\n")
            for (model, dataset), g in best.groupby([c for c in ["model", "dataset"]
                                                     if c in best.columns]):
                f.write(f"\n## {model} / {dataset}\n\n")
                piv = g.pivot_table(index="sam", columns="optimizer", values="value")
                lo = g.pivot_table(index="sam", columns="optimizer", values="ci_lo")
                hi = g.pivot_table(index="sam", columns="optimizer", values="ci_hi")
                opts = list(piv.columns)
                f.write("| sam | " + " | ".join(opts) + " |\n")
                f.write("|" + "---|" * (len(opts) + 1) + "\n")
                for sam in piv.index:
                    cells = [f"{scale*piv.loc[sam,o]:.1f} [{scale*lo.loc[sam,o]:.1f},{scale*hi.loc[sam,o]:.1f}]"
                             if np.isfinite(piv.loc[sam, o]) else "-" for o in opts]
                    f.write(f"| {sam} | " + " | ".join(cells) + " |\n")
        made.append("headline_tuned.md")

    # 2. The validation-selected hyperparameters actually used (the tuning outcome).
    rows = []
    oidx = os.path.join(out_root, "opt_search", "index.jsonl")
    if os.path.exists(oidx):
        for name, hp in S.select_tuned(oidx, "optimizer", preset.optimizers,
                                       domain=getattr(preset, "domain", "vision")).items():
            rows.append(dict(kind="optimizer", name=name,
                             hyperparameters="; ".join(f"{k}={v}" for k, v in hp.items())))
    sidx = os.path.join(out_root, "sam_search", "index.jsonl")
    if os.path.exists(sidx):
        for name, hp in S.select_tuned(sidx, "sam", preset.sams,
                                       domain=getattr(preset, "domain", "vision")).items():
            rows.append(dict(kind="sam", name=name,
                             hyperparameters="; ".join(f"{k}={v}" for k, v in hp.items())))
    if rows:
        import pandas as pd

        pd.DataFrame(rows).to_csv(os.path.join(tdir, "tuned_hyperparameters.csv"), index=False)
        made.append("tuned_hyperparameters.csv")

    # 3. Aggregate rankings (mean rank across model/dataset cells, with a bootstrap CI).
    if os.path.exists(hidx):
        best = A.select_best(A.load(hidx), report_metric=metric)
        rk_rows = []
        for by, cell in [("sam", ["model", "dataset", "optimizer"]),
                         ("optimizer", ["model", "dataset", "sam"])]:
            ranks: dict = {}
            # Rank only within complete cells (every compared method present) -- a method whose
            # runs failed in a cell would otherwise gift the others artificially good ranks.
            groups = list(best.groupby([x for x in cell if x in best.columns]))
            all_names = set(best[by])
            complete = [(k, c) for k, c in groups if set(c[by]) >= all_names]
            if not complete:
                print(f"    [rankings] WARNING: no complete '{by}' cell; ranking over "
                      f"incomplete cells")
                complete = groups
            for _, c in complete:
                # Average-rank ties: sequential ranks broken by row order are
                # pandas-version-dependent, so tied cells would print
                # different decimals on a re-run. A fully diverged cell ranks last.
                rks = A.rank_cells(c[f"{metric}_mean"], lower_is_better=lm)
                for name, r in zip(c[by], rks):
                    ranks.setdefault(name, []).append(float(r))
            rng = np.random.default_rng(0)
            for name, rs in ranks.items():
                rs = np.asarray(rs, float)
                boot = rng.choice(rs, size=(5000, rs.size), replace=True).mean(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rk_rows.append(dict(kind=by, name=name, mean_rank=round(float(rs.mean()), 3),
                                    rank_ci_lo=round(float(lo), 3), rank_ci_hi=round(float(hi), 3),
                                    n_cells=len(rs)))
        if rk_rows:
            import pandas as pd

            pd.DataFrame(rk_rows).sort_values(["kind", "mean_rank"]).to_csv(
                os.path.join(tdir, "rankings.csv"), index=False)
            made.append("rankings.csv")

    for m in made:
        print(f"    [table] {os.path.relpath(os.path.join(tdir, m), out_root)}")
    print(f"\n=== {len(made)} tables written to {tdir} ===")
    return 0


def cmd_all(args):
    cmd_run(args)
    return 0


# --------------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="Systematic hyperparameter search + figures.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "figures", "tables", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--preset", default="publication", choices=sorted(S.PRESETS))
        sp.add_argument("--out-dir", default="./results")
        sp.add_argument("--workers", type=int, default=12)
        sp.add_argument("--gpus", default=None,
                        help="comma-separated GPU ids to spread runs across (default: all visible)")
        sp.add_argument("--device", default=None)
        sp.add_argument("--download", action="store_true", default=False)
        sp.add_argument("--only", default=None, help="comma-separated study names to run")
        sp.add_argument("--no-figures", action="store_true", default=False)
        sp.add_argument("--dry-run", action="store_true", default=False)
        sp.add_argument("--allow-recompute", action="store_true", default=False,
                        help="run into an out-dir whose recorded runs match none of the plan")
    args = p.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "figures": cmd_figures, "tables": cmd_tables,
            "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
