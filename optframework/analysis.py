"""Read a search's ``index.jsonl`` and turn it into the statistics a paper reports.

Everything here is built around two commitments that make a hyperparameter study defensible:

1. **Uncertainty is always quantified.** Every aggregate over seeds carries a confidence
   interval -- a Student-*t* CI by default (:func:`seed_ci`): at the 3-5 seeds a study can
   afford, a 95% *t* interval contains the true mean 95% of the time and a 95% percentile
   bootstrap interval only 75-84% of the time; the bootstrap is available for comparison.
   Summaries over many values (expected performance, binned sensitivity, ranks over groups) use
   the bootstrap.

2. **Hyperparameters are selected on validation, never on test.** :func:`select_best` chooses
   each method's configuration by mean *validation* accuracy and then reports the *test*
   accuracy of that configuration -- the nested protocol that avoids the optimistic bias of
   peeking at the test split (a recurring flaw in optimizer comparisons; Choi et al. 2019).

The headline budget-aware estimator is :func:`expected_max_performance`: the *expected validation
performance* of the best of ``n`` random trials as a function of ``n`` (Dodge et al. 2019, "Show
Your Work"), computed with the unbiased estimator of Tang et al. (2020, "Showing Your Work Doesn't
Always Work"). Plotting it for each method compares them at *equal tuning budget* with a bootstrap
band -- the fair answer to "which method wins, and how much did tuning cost?".
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

DEFAULT_CELL_KEYS = ("sam", "optimizer", "model", "dataset")

# Settings beyond the hyperparameters that change what a run computes or reports. Runs that
# differ in one of them are different configurations: they are never pooled as seeds of one
# configuration, nor collapsed as duplicates of one run. (Execution settings -- device, output
# directory, dataloader workers, compilation, the probes -- are not among them.)
PROTOCOL_COLUMNS = ("epochs", "batch_size", "val_fraction", "warmup_epochs", "min_lr",
                    "label_smoothing", "augment", "block_size", "max_train_blocks",
                    "max_eval_blocks", "pretrained", "fp32_lm_loss")

# Two recorded values of one setting closer than this (relative) are one value written twice:
# a log-grid point can differ in its last bit between NumPy versions, and a value that went
# through an imprecise parse in its last digits.
FLOAT_RTOL = 1e-9

# The interval over seeds that every table and figure reports (see :func:`seed_ci`).
SEED_CI = "t"


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load(paths, dedupe: bool = True) -> "pd.DataFrame":
    """Load one or more ``index.jsonl`` files (path, list of paths, or glob) into a DataFrame.

    List-valued hyperparameters (e.g. ``optimizer.betas``) are converted to tuples so they can
    be used as group keys; a ``__source__`` column records which index each row came from.
    Floats are parsed exactly (``precise_float``), so a selected hyperparameter is the value that
    was searched, not one a digit off. Within a cell, recorded values of one setting that differ
    by less than :data:`FLOAT_RTOL` are mapped onto one value, and SAF rows written before the
    index recorded effective values get SAF's effective ``kl_start_epoch``. With ``dedupe``, a
    run recorded twice in one index counts once (:func:`drop_duplicate_runs`).
    """
    import glob as _glob

    import pandas as pd

    if isinstance(paths, str):
        files = sorted(_glob.glob(paths)) if any(c in paths for c in "*?[") else [paths]
    else:
        files = list(paths)
    frames = []
    for f in files:
        try:
            with open(f) as fh:
                df = pd.read_json(fh, lines=True, precise_float=True)
        except ValueError:
            # A child killed mid-append can leave one truncated line that poisons the whole-file
            # parse forever (the next append concatenates onto it). Fall back to per-line parsing
            # so one bad line costs one row, not every selection/figure/table downstream.
            df = _load_tolerant(f, pd)
            if df is None:
                continue
        df["__source__"] = f
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no index files matched: {paths}")
    out = pd.concat(frames, ignore_index=True)
    out = _hashable(out)
    out = _effective_saf_start(out)
    out = _merge_float_noise(out, [c for c in out.columns if c.startswith(("sam.", "optimizer."))
                                   or c in PROTOCOL_COLUMNS])
    return drop_duplicate_runs(out) if dedupe else out


def _load_tolerant(path, pd):
    """Parse an index.jsonl line by line, skipping unparseable lines with a loud warning."""
    import json as _json

    rows, bad = [], 0
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(_json.loads(ln))
            except Exception:
                bad += 1
    if bad:
        print(f"[analysis] WARNING: skipped {bad} unparseable line(s) in {path}")
    return pd.DataFrame(rows) if rows else None


def _hashable(df):
    """Make list-valued cells (unhashable) usable as group keys by converting them to tuples."""
    for col in df.columns:
        if df[col].apply(lambda v: isinstance(v, list)).any():
            df[col] = df[col].apply(lambda v: tuple(v) if isinstance(v, list) else v)
    return df


def _effective_saf_start(df):
    """SAF never starts its KL term before ``lookback`` epochs of outputs exist, so it runs with
    ``kl_start_epoch = max(kl_start_epoch, lookback)``. Index rows record that effective value;
    rows written before they did carry the requested one. Give those the effective value too, so
    the rows of one configuration agree whichever version wrote them (applying it twice is
    harmless)."""
    cols = ("sam", "sam.kl_start_epoch", "sam.lookback")
    if all(c in df.columns for c in cols):
        m = ((df["sam"] == "saf") & df["sam.kl_start_epoch"].notna()
             & df["sam.lookback"].notna()).to_numpy()
        if m.any():
            start = df.loc[m, "sam.kl_start_epoch"].to_numpy(dtype=float)
            look = df.loc[m, "sam.lookback"].to_numpy(dtype=float)
            if (start < look).any():
                df = df.copy()
                df.loc[m, "sam.kl_start_epoch"] = np.maximum(start, look)
    return df


def _merge_float_noise(df, cols, by=DEFAULT_CELL_KEYS):
    """Within each cell (``by``), map the float values of each column in ``cols`` that differ by
    less than :data:`FLOAT_RTOL` relative onto one value: the most frequent, then the smallest.
    Floats inside tuple values (``betas``) are mapped element by element. Without this, runs of
    one configuration written by different versions (a last-bit grid difference, an imprecisely
    parsed selection) would split into separate configurations and their seeds into separate
    means."""
    import math
    from collections import Counter

    by = [k for k in by if k in df.columns]
    groups = df.groupby(by, dropna=False).indices.values() if by else [np.arange(len(df))]
    replace: dict = {}
    for col in cols:
        values = df[col].to_numpy()
        for idx in groups:
            counts = Counter()
            for v in values[idx]:
                for x in (v if isinstance(v, tuple) else (v,)):
                    if isinstance(x, float) and math.isfinite(x):
                        counts[x] += 1
            if len(counts) < 2:
                continue
            xs = sorted(counts)
            clusters, cur = [], [xs[0]]
            for x in xs[1:]:
                if math.isclose(x, cur[0], rel_tol=FLOAT_RTOL, abs_tol=0.0):
                    cur.append(x)
                else:
                    clusters.append(cur)
                    cur = [x]
            clusters.append(cur)
            mapping = {}
            for cl in clusters:
                if len(cl) > 1:
                    rep = min(cl, key=lambda x: (-counts[x], x))
                    mapping.update({x: rep for x in cl if x != rep})
            if mapping:
                for i in idx:
                    v = values[i]
                    if isinstance(v, tuple):
                        nv = tuple(mapping.get(x, x) if isinstance(x, float) else x for x in v)
                        changed = nv != v
                    else:
                        nv = mapping.get(v, v) if isinstance(v, float) else v
                        changed = nv is not v
                    if changed:
                        replace.setdefault(col, {})[i] = nv
    if replace:
        df = df.copy()
        for col, changes in replace.items():
            vals = df[col].to_numpy(dtype=object).copy()
            for i, nv in changes.items():
                vals[i] = nv
            df[col] = _series_like(df[col], vals)
    return df


def _series_like(col, values):
    """``values`` as a Series with ``col``'s index, keeping a numeric dtype when possible."""
    import pandas as pd

    out = pd.Series(values, index=col.index, name=col.name)
    if col.dtype.kind in "fiu":
        out = out.astype(col.dtype if col.dtype.kind == "f" else float)
    return out


def protocol_columns(df) -> list[str]:
    """The :data:`PROTOCOL_COLUMNS` present in ``df`` that take more than one value (a missing
    value -- a row written before the column was recorded -- does not count as a value)."""
    return [c for c in PROTOCOL_COLUMNS if c in df.columns and df[c].nunique(dropna=True) > 1]


def _fill_protocol_gaps(df, keys, cols):
    """Rows written before a protocol column was recorded hold NaN there. Within each group of
    ``keys``, such a row takes the group's one recorded value; where the group recorded several,
    the row stays NaN (a configuration of its own) and a warning says so."""
    keys = [k for k in keys if k in df.columns]
    out = df
    for c in cols:
        miss = out[c].isna()
        if not miss.any():
            continue
        if out is df:
            out = df.copy()
        def one(s):
            v = s.dropna()
            return v.iloc[0] if v.nunique() == 1 else np.nan

        def several(s):
            return float(s.dropna().nunique() > 1)

        if keys:
            g = out.groupby(keys, dropna=False)[c]
            fill, ambiguous = g.transform(one), g.transform(several)
        else:
            fill = _series_like(out[c], [one(out[c])] * len(out))
            ambiguous = _series_like(out[c], [several(out[c])] * len(out))
        out[c] = out[c].where(~miss, fill)
        left = int((miss & (ambiguous > 0)).sum())
        if left:
            print(f"[analysis] WARNING: {left} row(s) do not record '{c}' and their configuration "
                  f"recorded several values of it; they are kept as a configuration of their own")
    return out


def drop_duplicate_runs(df, cell_keys=DEFAULT_CELL_KEYS):
    """Rows that record the same run twice in one index, counted once (the first is kept).

    Two rows are the same run when they share the run id, or the cell, seed, every hyperparameter
    and every protocol setting (:data:`PROTOCOL_COLUMNS`). Pooling such rows would count one run as
    several seeds and narrow every interval built on them; a warning names how many were dropped.
    """
    if not len(df):
        return df
    src = ["__source__"] if "__source__" in df.columns else []
    dup = df.duplicated(subset=src + ["run_id"], keep="first") if "run_id" in df.columns else \
        np.zeros(len(df), bool)
    keys = src + [k for k in list(cell_keys) + ["seed"] if k in df.columns] + \
        [c for c in df.columns if c.startswith(("sam.", "optimizer."))]
    proto = [c for c in PROTOCOL_COLUMNS if c in df.columns]
    if "seed" in df.columns:
        filled = _fill_protocol_gaps(df, keys, proto)
        dup = dup | filled.duplicated(subset=keys + proto, keep="first").to_numpy()
    n = int(np.sum(dup))
    if n:
        ids = df.loc[dup, "run_id"].head(3).tolist() if "run_id" in df.columns else []
        print(f"[analysis] WARNING: dropped {n} row(s) that repeat a run already in the same index "
              f"(same configuration and seed){'; e.g. ' + ', '.join(map(str, ids)) if ids else ''}")
        df = df.loc[~np.asarray(dup)].reset_index(drop=True)
    return df


def hparam_columns(df, target: str | None = None) -> list[str]:
    """The resolved-hyperparameter columns (``sam.*`` / ``optimizer.*``) present in the index."""
    prefixes = {"sam": ("sam.",), "optimizer": ("optimizer.",), None: ("sam.", "optimizer.")}[target]
    cols = [c for c in df.columns if c.startswith(prefixes)]
    # Drop columns that never vary (a fixed const adds nothing to a group key or a sensitivity axis).
    return [c for c in cols if df[c].nunique(dropna=False) > 1]


# --------------------------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------------------------
def rank_values(values) -> np.ndarray:
    """Cell means as they are ranked: rounded to nine decimals, so that cells with bit-identical seeds tie.

    The mean of the same seed values can differ in its last bit when pandas sums them in another row
    order (3.6e-15 between two 124M language cells), and ``rankdata`` then orders the cells strictly
    instead of giving both the average rank. bfloat16 evaluation makes identical language perplexities
    common, while distinct cells differ by at least one evaluation step, far more than 1e-9, so the
    rounding removes summation noise and nothing else."""
    return np.round(np.asarray(values, dtype=float), 9)


def rank_cells(values, lower_is_better: bool = False) -> np.ndarray:
    """Average ranks (1 = best) of the cell means of one comparable group, as Table 2 ranks them.

    The means go through :func:`rank_values` first. A cell whose seeds all diverged has a NaN mean;
    it ranks last, as a failed method should, instead of turning every rank in its group into NaN
    (``rankdata`` propagates a single NaN to the whole array)."""
    from scipy.stats import rankdata

    v = rank_values(values)
    v = v if lower_is_better else -v
    return rankdata(np.where(np.isnan(v), np.inf, v), method="average")


# --------------------------------------------------------------------------------------------
# Confidence intervals
# --------------------------------------------------------------------------------------------
def bootstrap_ci(values: Sequence[float], statistic: Callable = np.mean, n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI of ``statistic`` over ``values``: ``(point, lo, hi)``.

    Meant for summaries over many values (e.g. binned sensitivity); for a mean over 3-5 seeds use
    :func:`seed_ci`, as this interval then contains the true mean only about 75-84% of the time
    instead of 95%. With <2 values the interval collapses to the point estimate.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    point = float(statistic(v)) if v.size else float("nan")
    if v.size < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    boot = statistic(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def normal_ci(values: Sequence[float], alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Student-*t* CI of the mean: ``(mean, lo, hi, sem)``. Falls back to the normal quantile
    if SciPy is unavailable. With <2 values the interval collapses to the point estimate."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(v.mean())
    if v.size < 2:
        return mean, mean, mean, 0.0
    sem = float(v.std(ddof=1) / np.sqrt(v.size))
    try:
        from scipy.stats import t

        q = float(t.ppf(1 - alpha / 2, df=v.size - 1))
    except Exception:
        q = 1.959963984540054
    return mean, mean - q * sem, mean + q * sem, sem


def seed_ci(values: Sequence[float], alpha: float = 0.05, method: str | None = None,
            seed: int = 0, n_boot: int = 10000) -> tuple[float, float, float]:
    """Confidence interval of a mean over seeds: ``(mean, lo, hi)``.

    ``method="t"`` (the default, :data:`SEED_CI`) is the Student-*t* interval: at the 3-5 seeds a
    study affords, a 95% *t* interval contains the true mean 95% of the time (for normal seed
    results), while a 95% percentile bootstrap interval (``method="bootstrap"``) does so only
    about 75% of the time at n = 3 and 84% at n = 5 (and 50% at n = 2), so the bootstrap is
    kept for comparison only. Non-finite values (diverged seeds) are dropped; with fewer than
    two values the interval collapses to the point estimate."""
    method = method or SEED_CI
    if method in ("t", "normal"):
        mean, lo, hi, _ = normal_ci(values, alpha)
        return mean, lo, hi
    if method == "bootstrap":
        return bootstrap_ci(values, alpha=alpha, seed=seed, n_boot=n_boot)
    raise ValueError(f"unknown CI method '{method}' (use 't' or 'bootstrap')")


# --------------------------------------------------------------------------------------------
# Seed aggregation and configuration selection
# --------------------------------------------------------------------------------------------
def _cells(df, keys):
    """``(first_row, sub_frame)`` per group of ``keys`` (the whole frame if there are none).
    Group values are read from the group's first row, which is unambiguous even for a single
    tuple-valued key, whatever the pandas version."""
    if not keys:
        yield df.iloc[0], df
        return
    for _, sub in df.groupby(keys, dropna=False, sort=True):
        yield sub.iloc[0], sub


def config_columns(df) -> list[str]:
    """The columns that tell configurations apart within a cell: the varying hyperparameters
    and the varying protocol settings (:data:`PROTOCOL_COLUMNS`). Rows that agree on all of them
    differ only by seed and are pooled."""
    return list(dict.fromkeys(hparam_columns(df) + protocol_columns(df)))


def _with_protocol_gaps_filled(df, cell_keys):
    proto = protocol_columns(df)
    return _fill_protocol_gaps(df, list(cell_keys) + hparam_columns(df), proto) if proto else df


def aggregate_seeds(df, metric: str = "test_acc_at_best_val", group_keys=DEFAULT_CELL_KEYS,
                    ci: str | None = None, alpha: float = 0.05, seed: int = 0):
    """Aggregate ``metric`` over seeds within each unique configuration.

    A "configuration" is every group key plus every *varying* hyperparameter and protocol column
    (:func:`config_columns`), so rows that differ only by seed are pooled. Returns one row per
    configuration with ``mean/std/sem/count`` and a ``[ci_lo, ci_hi]`` interval
    (:func:`seed_ci`; Student-*t* unless ``ci="bootstrap"``), sorted by ``mean`` descending (ties
    keep the configuration order, so the table is the same on every run).
    """
    import pandas as pd

    keys = list(dict.fromkeys([k for k in group_keys if k in df.columns] + config_columns(df)))
    if len(df) == 0:
        return pd.DataFrame(columns=keys + ["mean", "std", "sem", "ci_lo", "ci_hi", "count"])
    df = _with_protocol_gaps_filled(df, [k for k in group_keys if k in df.columns])
    rows = []
    for first, sub in _cells(df, keys):
        series = sub[metric].to_numpy(dtype=float)
        # Diverged seeds log NaN; statistics describe the surviving seeds and ``count`` must say
        # how many those are (a 1-of-3-seed mean must not present itself as a 3-seed mean).
        finite = series[np.isfinite(series)]
        mean, lo, hi = seed_ci(finite, alpha=alpha, method=ci, seed=seed)
        sem = float(np.std(finite, ddof=1) / np.sqrt(len(finite))) if len(finite) > 1 else 0.0
        row = {k: first[k] for k in keys}
        row.update(mean=mean, std=float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
                   sem=sem, ci_lo=lo, ci_hi=hi, count=int(finite.size))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean", ascending=False, kind="mergesort").reset_index(
        drop=True)


def _best_config(means, lost, lower_is_better: bool = False) -> int:
    """Index of the configuration to select, from each configuration's mean score over its
    finite seeds and its number of seeds without a finite score (``lost``: diverged runs).

    A configuration that lost a seed is not selected while one that lost fewer exists, however
    high the mean of its surviving seeds: among the configurations with a finite mean, those
    that lost the fewest seeds compete, and the best mean wins (the first one on an exact tie).
    Without a finite mean anywhere the first configuration is returned."""
    means = np.asarray(means, dtype=float)
    lost = np.asarray(lost)
    ok = np.isfinite(means)
    if not ok.any():
        return 0
    score = np.where(ok & (lost == lost[ok].min()), means, np.nan)
    return int(np.nanargmin(score) if lower_is_better else np.nanargmax(score))


def select_best(df, cell_keys=("sam", "optimizer", "model", "dataset"),
                select_metric: str = "best_val_acc", report_metric: str = "test_acc_at_best_val",
                alpha: float = 0.05, seed: int = 0, ci: str | None = None, extra_means=(),
                lower_is_better: bool = False):
    """Pick each cell's best configuration on validation; report its test metric with a CI.

    For every cell (a unique combination of ``cell_keys`` present in the data) this:
      1. aggregates ``select_metric`` over seeds for each configuration (hyperparameters and
         protocol settings, :func:`config_columns`),
      2. selects the configuration with the highest mean, or the lowest with
         ``lower_is_better`` (the model-selection step -- on *validation*; an exact tie goes to
         the first configuration in sorted order). A seed without a finite score is a diverged
         run: a configuration that lost seeds is selected only if every other one lost at least
         as many (:func:`_best_config`),
      3. reports that configuration's ``report_metric`` aggregated over seeds, with a CI
         (:func:`seed_ci`, Student-*t* unless ``ci="bootstrap"``; the generalization estimate --
         on *test*, never selected upon).

    Returns one row per cell: the winning configuration, ``<report_metric>_mean`` and its
    ``[ci_lo, ci_hi]``, the selected validation score, ``n_seeds`` (the seeds behind the mean:
    finite values only) and ``n_runs`` (all runs of the configuration, diverged ones included),
    sorted by the reported mean (descending; ties keep the cell order, so the table is the same on
    every run). For each column in ``extra_means`` it adds ``<column>_mean``, the mean over the
    selected configuration's runs (e.g. its training cost).
    """
    import pandas as pd

    cell_keys = [k for k in cell_keys if k in df.columns]
    group_cols = config_columns(df)
    if len(df) == 0:
        return pd.DataFrame(columns=list(cell_keys) + [f"{report_metric}_mean", "ci_lo", "ci_hi",
                                                       f"{select_metric}_sel", "n_seeds", "n_runs",
                                                       "n_configs"])
    df = _with_protocol_gaps_filled(df, cell_keys)
    rows = []
    for first, cell in _cells(df, cell_keys):
        if group_cols:
            finite = cell[select_metric].where(np.isfinite(cell[select_metric].astype(float)))
            g = cell.assign(__score__=finite.astype(float),
                            __lost__=finite.isna().astype(int)).groupby(
                group_cols, dropna=False, sort=True)
            sel = g["__score__"].mean().to_numpy(dtype=float)
            lost = g["__lost__"].sum().to_numpy()
            gid = g.ngroup().to_numpy()
            best = cell[gid == _best_config(sel, lost, lower_is_better)]
            n_configs = len(sel)
        else:
            best, n_configs = cell, 1
        report = best[report_metric].to_numpy(dtype=float)
        mean, lo, hi = seed_ci(report, alpha=alpha, method=ci, seed=seed)
        row = {k: first[k] for k in cell_keys}
        row.update({c: best.iloc[0][c] for c in group_cols})
        row.update(**{f"{report_metric}_mean": mean, "ci_lo": lo, "ci_hi": hi,
                      f"{select_metric}_sel": float(best[select_metric].mean()),
                      # n_seeds counts the seeds that actually contribute to the mean/CI
                      # (diverged seeds log NaN and are dropped from both); n_runs counts them all.
                      "n_seeds": int(np.isfinite(report).sum()), "n_runs": int(report.size),
                      "n_configs": int(n_configs)})
        for col in extra_means:
            if col in best.columns:
                row[f"{col}_mean"] = float(np.nanmean(best[col].to_numpy(dtype=float))) \
                    if best[col].notna().any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(f"{report_metric}_mean", ascending=False,
                                          kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Budget-aware reporting: expected best performance vs. number of trials (Dodge et al. 2019)
# --------------------------------------------------------------------------------------------
def _expected_max_weights(K: int, budgets: Sequence[int], unbiased: bool = True) -> np.ndarray:
    """Weights ``W`` (one row per budget, one column per sorted score) such that
    ``W @ sorted_scores`` is the expected best-of-``n`` estimate from a pool of ``K`` scores.

    ``unbiased=True``: row ``n`` holds ``C(i-1, n-1) / C(K, n)`` for ``i = 1..K``, the chance that
    the ``i``-th smallest score is the best of ``n`` trials drawn *without* replacement (Tang et
    al. 2020); it needs ``1 <= n <= K``. ``unbiased=False``: ``(i/K)**n - ((i-1)/K)**n``, the same
    chance for draws *with* replacement (Dodge et al. 2019). The binomial coefficients are taken
    in log space and each row is divided by its sum, which is ``C(K, n)`` (the hockey-stick
    identity), so large pools do not overflow; weights too small for a float become 0."""
    budgets = np.asarray(list(budgets), dtype=int)
    if K < 1:
        raise ValueError("expected-max weights need a pool of at least one score")
    if budgets.size and budgets.min() < 1:
        raise ValueError(f"budgets must be >= 1, got {budgets.min()}")
    if unbiased and budgets.size and budgets.max() > K:
        raise ValueError(
            f"the unbiased estimator covers budgets up to the pool size ({K}), got "
            f"{budgets.max()}; unbiased=False extrapolates with Dodge et al.'s estimator")
    i = np.arange(1, K + 1)
    W = np.zeros((budgets.size, K))
    if not unbiased:
        for j, n in enumerate(budgets):
            W[j] = (i / K) ** n - ((i - 1) / K) ** n
        return W
    lg = np.array([math.nan] + [math.lgamma(x) for x in range(1, K + 1)])  # lg[x] = log (x-1)!
    for j, n in enumerate(budgets):
        k = i[i >= n]
        log_c = lg[k] - lg[n] - lg[k - n + 1]  # log C(k-1, n-1)
        w = np.exp(log_c - log_c.max())
        W[j, k - 1] = w / w.sum()  # sum_k C(k-1, n-1) = C(K, n)
    return W


def expected_max_performance(scores: Sequence[float], budgets: Sequence[int] | None = None,
                             n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                             unbiased: bool = True):
    """Expected best-of-``n`` performance vs. budget ``n``, with a bootstrap band.

    Given the pool of ``K`` per-trial scores ``v_(1) <= ... <= v_(K)`` from a random or
    quasi-random search, this estimates the expected maximum of ``n`` independent trials, Dodge et
    al.'s (2019) expected validation performance: what a practitioner should expect from a method
    after ``n`` tuning trials, which makes method comparisons *budget-fair*.

    By default it uses the unbiased estimator of Tang et al. (2020, "Showing Your Work Doesn't
    Always Work", proof of Theorem 1): the mean, over all ``n``-subsets of the pool, of the
    subset's best score::

        E[max_n] = sum_i  v_(i) * C(i-1, n-1) / C(K, n)            (1 <= n <= K)

    ``unbiased=False`` gives Dodge et al.'s closed form, which draws the ``n`` trials from the
    pool with replacement::

        E[max_n] = sum_i  v_(i) * [ (i/K)**n - ((i-1)/K)**n ]

    That estimate never exceeds the unbiased one (they are equal only at ``n = 1`` or when all
    ``K`` scores tie), so it is biased low (Tang et al., Theorem 1); unlike the unbiased
    estimator it extends to budgets beyond ``K``.

    The band is a percentile bootstrap over resampled trial pools. A resampled pool repeats
    scores, so the resampled estimates centre on Dodge et al.'s value rather than on the unbiased
    one: the band is shifted down relative to the unbiased curve, and at ``n = K`` its upper
    edge is the curve itself. Returns ``(budgets, mean, lo, hi)`` arrays. Raises ``ValueError``
    when no score is finite, when a budget is not a whole number or is below 1, when a budget
    exceeds ``K`` under ``unbiased=True``, or when ``n_boot < 1``.
    """
    v = np.sort(np.asarray(scores, dtype=float))
    v = v[np.isfinite(v)]
    K = v.size
    if K == 0:
        raise ValueError("no scores to compute expected-max performance")
    if budgets is None:
        budgets = list(range(1, K + 1))
    raw = np.asarray(list(budgets), dtype=float)
    if raw.size and not np.all(raw == np.round(raw)):
        raise ValueError(f"budgets must be whole numbers of trials, got {raw.tolist()}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    budgets = raw.astype(int)
    W = _expected_max_weights(K, budgets, unbiased=unbiased)

    mean = W @ v
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(budgets)))
    for b in range(n_boot):
        boots[b] = W @ np.sort(rng.choice(v, size=K, replace=True))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return budgets, mean, lo, hi


def per_config_scores(df, cell, score_metric: str = "best_val_acc",
                      cell_keys=("sam", "optimizer", "model", "dataset")) -> np.ndarray:
    """The per-configuration scores (seed-averaged ``score_metric``) for one cell -- the trial
    pool that feeds :func:`expected_max_performance`. Each sampled configuration is one trial,
    scored by its mean over seeds; a method with no hyperparameters (ERM) is one configuration
    and so one trial, never one trial per seed."""
    cell_keys = [k for k in cell_keys if k in df.columns and k in cell]
    mask = np.logical_and.reduce([df[k] == cell[k] for k in cell_keys]) if cell_keys else np.ones(
        len(df), bool)
    sub = df[mask]
    if not len(sub):
        return np.array([], dtype=float)
    cols = config_columns(sub)
    if not cols:
        return np.array([np.nanmean(sub[score_metric].to_numpy(dtype=float))])
    sub = _with_protocol_gaps_filled(sub, cell_keys)
    return sub.groupby(cols, dropna=False)[score_metric].mean().to_numpy(dtype=float)


# --------------------------------------------------------------------------------------------
# Marginal sensitivity (partial dependence) and Pareto fronts
# --------------------------------------------------------------------------------------------
def marginal_sensitivity(df, hp_col: str, metric: str = "best_val_acc", n_bins: int = 8,
                         log: bool | None = None, n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0):
    """Marginal effect of one hyperparameter on ``metric``, with bootstrap CIs per bin.

    For a continuous ``hp_col`` the values are split into ``n_bins`` quantile bins (on a log axis
    when ``log`` is true or auto-detected from a wide positive range); for a discrete column each
    distinct value is its own bin. Numeric values of any type count (an integer column read by
    pandas holds NumPy integers). A column of non-numeric values (a tuple-valued choice such as
    ``betas``) is categorical: each distinct value is a bin and ``centers`` holds the values
    themselves, in sorted order. Returns ``(centers, mean, lo, hi, counts)`` -- the data behind a
    sensitivity curve that reveals which hyperparameters a method is robust or brittle to.
    """
    x = df[hp_col].to_numpy()
    y = df[metric].to_numpy(dtype=float)
    empty = (np.array([]),) * 5
    present = np.array([v is not None and not _isnan(v) for v in x])
    numeric = np.array([_is_num(v) for v in x])
    if not (present & np.isfinite(y)).any():
        return empty
    if not numeric[present].all():                       # categorical (e.g. tuple-valued betas)
        keep = present & np.isfinite(y)
        cats = sorted({v for v in x[keep]}, key=lambda v: (str(type(v)), v))
        centers, means, los, his, counts = [], [], [], [], []
        for c in cats:
            yi = y[keep][np.array([v == c for v in x[keep]])]
            m, lo, hi = bootstrap_ci(yi, n_boot=n_boot, alpha=alpha, seed=seed)
            centers.append(c); means.append(m); los.append(lo); his.append(hi)
            counts.append(int(yi.size))
        out = np.empty(len(centers), dtype=object)
        out[:] = centers
        return (out, np.array(means), np.array(los), np.array(his), np.array(counts))
    finite = np.isfinite(y) & numeric
    x, y = x[finite].astype(float), y[finite]
    if x.size == 0:
        return empty
    distinct = np.unique(x)
    if distinct.size <= max(n_bins, 6):  # treat as discrete/categorical
        centers, means, los, his, counts = [], [], [], [], []
        for c in distinct:
            yi = y[x == c]
            m, lo, hi = bootstrap_ci(yi, n_boot=n_boot, alpha=alpha, seed=seed)
            centers.append(float(c)); means.append(m); los.append(lo); his.append(hi)
            counts.append(int(yi.size))
        return (np.array(centers), np.array(means), np.array(los), np.array(his), np.array(counts))
    if log is None:
        log = x.min() > 0 and (x.max() / max(x.min(), 1e-12)) > 50
    xs = np.log10(x) if log else x
    edges = np.quantile(xs, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    centers, means, los, his, counts = [], [], [], [], []
    for b in range(n_bins):
        m = (xs >= edges[b]) & (xs < edges[b + 1])
        if m.sum() == 0:
            continue
        ctr = float(10 ** np.median(xs[m])) if log else float(np.median(xs[m]))
        mean, lo, hi = bootstrap_ci(y[m], n_boot=n_boot, alpha=alpha, seed=seed)
        centers.append(ctr); means.append(mean); los.append(lo); his.append(hi)
        counts.append(int(m.sum()))
    return (np.array(centers), np.array(means), np.array(los), np.array(his), np.array(counts))


# --------------------------------------------------------------------------------------------
# Ranks across groups of comparable cells
# --------------------------------------------------------------------------------------------
def rank_table(best, by: str, group_keys, metric: str, lower_is_better: bool = False,
               n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean rank of each ``by`` value (an optimizer or sharpness method) over groups of comparable
    cells, with a percentile-bootstrap interval: ``{name: (mean_rank, lo, hi, n_groups)}``.

    ``best`` is :func:`select_best` output; a group is one combination of ``group_keys`` (e.g.
    model, dataset and the other axis). Only groups that hold every compared name are ranked, so
    every name is ranked against the same competitors; ties take their average rank, with cell
    means compared at nine decimals (:func:`rank_values`); a cell whose every seed diverged (NaN
    mean) ranks last. The bootstrap resamples each name's group ranks, ``n_boot`` times, drawing
    for all names from one ``default_rng(seed)`` stream in the order the names first appear (groups
    in sorted key order, cells in ``best``'s order). The endpoints depend on that order, so every
    table, figure and check computes them here and they agree."""
    keys = [k for k in group_keys if k in best.columns]
    names = set(best[by])
    ranks: dict = {}
    groups = list(best.groupby(keys, sort=True)) if keys else [((), best)]
    complete = [c for _, c in groups if set(c[by]) >= names]
    if not complete:
        print(f"    [rankings] WARNING: no group holds every '{by}' value; ranking over "
              f"incomplete groups (ranks are not strictly comparable)")
        complete = [c for _, c in groups]
    for c in complete:
        for name, r in zip(c[by], rank_cells(c[f"{metric}_mean"], lower_is_better)):
            ranks.setdefault(name, []).append(float(r))
    rng = np.random.default_rng(seed)
    out = {}
    for name, rs in ranks.items():
        rs = np.asarray(rs, float)
        boot = rng.choice(rs, size=(n_boot, rs.size), replace=True).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = (float(rs.mean()), float(lo), float(hi), int(rs.size))
    return out


def pareto_front(points, x_key: str, y_key: str, minimize_x: bool = True, maximize_y: bool = True):
    """Indices/rows of ``points`` (a DataFrame) on the Pareto frontier of (``x_key``, ``y_key``).

    Defaults select the *efficient* frontier: lowest cost ``x`` for highest accuracy ``y`` -- the
    accuracy/compute trade-off that decides whether a "for free" method is actually worth it.
    Returns the frontier as a DataFrame sorted by ``x_key``.
    """
    df = points.copy()
    xs = df[x_key].to_numpy(dtype=float) * (1 if minimize_x else -1)
    ys = df[y_key].to_numpy(dtype=float) * (-1 if maximize_y else 1)
    # Sort by cost ascending, breaking ties by the better objective first, so a point that is
    # tied on cost but worse on accuracy is correctly recognised as dominated.
    order = np.lexsort((ys, xs))
    keep, best = [], np.inf
    for idx in order:
        if ys[idx] < best - 1e-12:
            keep.append(idx)
            best = ys[idx]
    return df.iloc[sorted(keep)].reset_index(drop=True)


def _is_num(v) -> bool:
    import numbers

    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _isnan(v) -> bool:
    return isinstance(v, (float, np.floating)) and v != v
