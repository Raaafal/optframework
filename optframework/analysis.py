"""Read a search's ``index.jsonl`` and turn it into the statistics a paper reports.

Everything here is built around two commitments that make a hyperparameter study defensible:

1. **Uncertainty is always quantified.** Every aggregate carries a confidence interval -- a
   percentile **bootstrap** CI by default (no normality assumption; honest for the 3-10 seeds a
   study can afford), with a Student-*t* normal CI available for comparison.

2. **Hyperparameters are selected on validation, never on test.** :func:`select_best` chooses
   each method's configuration by mean *validation* accuracy and then reports the *test*
   accuracy of that configuration -- the nested protocol that avoids the optimistic bias of
   peeking at the test split (a recurring flaw in optimizer comparisons; Choi et al. 2019).

The headline budget-aware estimator is :func:`expected_max_performance`: the *expected validation
performance* of the best of ``n`` random trials as a function of ``n`` (Dodge et al. 2019, "Show
Your Work"). Plotting it for each method compares them at *equal tuning budget* with a bootstrap
band -- the fair answer to "which method wins, and how much did tuning cost?".
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

DEFAULT_CELL_KEYS = ("sam", "optimizer", "model", "dataset")


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load(paths) -> "pd.DataFrame":
    """Load one or more ``index.jsonl`` files (path, list of paths, or glob) into a DataFrame.

    List-valued hyperparameters (e.g. ``optimizer.betas``) are converted to tuples so they can
    be used as group keys; a ``__source__`` column records which index each row came from.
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
                df = pd.read_json(fh, lines=True)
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
    return _hashable(out)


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

    Distribution-free -- the right default when a configuration has only a handful of seeds and
    normality cannot be assumed. With <2 values the interval collapses to the point estimate.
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


# --------------------------------------------------------------------------------------------
# Seed aggregation and configuration selection
# --------------------------------------------------------------------------------------------
def aggregate_seeds(df, metric: str = "test_acc_at_best_val", group_keys=DEFAULT_CELL_KEYS,
                    ci: str = "bootstrap", alpha: float = 0.05, seed: int = 0):
    """Aggregate ``metric`` over seeds within each unique configuration.

    A "configuration" is every group key plus every *varying* hyperparameter column, so rows
    that differ only by seed are pooled. Returns one row per configuration with
    ``mean/std/sem/count`` and a ``[ci_lo, ci_hi]`` interval (bootstrap or normal).
    """
    import pandas as pd

    keys = [k for k in group_keys if k in df.columns] + hparam_columns(df)
    keys = list(dict.fromkeys(keys))  # de-dup, preserve order
    if len(df) == 0:
        return pd.DataFrame(columns=keys + ["mean", "std", "sem", "ci_lo", "ci_hi", "count"])
    rows = []
    for vals, sub in df.groupby(keys, dropna=False):
        series = sub[metric].to_numpy(dtype=float)
        # Diverged seeds log NaN; statistics describe the surviving seeds and ``count`` must say
        # how many those are (a 1-of-3-seed mean must not present itself as a 3-seed mean).
        finite = series[np.isfinite(series)]
        if ci == "normal":
            mean, lo, hi, sem = normal_ci(finite, alpha)
        else:
            mean, lo, hi = bootstrap_ci(finite, alpha=alpha, seed=seed)
            sem = float(np.std(finite, ddof=1) / np.sqrt(len(finite))) if len(finite) > 1 else 0.0
        row = dict(zip(keys, vals if isinstance(vals, tuple) else (vals,)))
        row.update(mean=mean, std=float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
                   sem=sem, ci_lo=lo, ci_hi=hi, count=int(finite.size))
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)
    return out


def select_best(df, cell_keys=("sam", "optimizer", "model", "dataset"),
                select_metric: str = "best_val_acc", report_metric: str = "test_acc_at_best_val",
                alpha: float = 0.05, seed: int = 0):
    """Pick each cell's best configuration on validation; report its test metric with a CI.

    For every cell (a unique combination of ``cell_keys`` present in the data) this:
      1. aggregates ``select_metric`` over seeds for each hyperparameter configuration,
      2. selects the configuration with the highest mean (the model-selection step -- on
         *validation*),
      3. reports that configuration's ``report_metric`` aggregated over seeds, with a bootstrap
         CI (the generalization estimate -- on *test*, never selected upon).

    Returns one row per cell: the winning hyperparameters, ``<report_metric>_mean`` and its
    ``[ci_lo, ci_hi]``, plus the selected validation score and seed count.
    """
    import pandas as pd

    cell_keys = [k for k in cell_keys if k in df.columns]
    hp_cols = hparam_columns(df)
    if len(df) == 0:
        return pd.DataFrame(columns=list(cell_keys) + [f"{report_metric}_mean", "ci_lo", "ci_hi",
                                                       f"{select_metric}_sel", "n_seeds", "n_configs"])
    rows = []
    for cell_vals, cell in df.groupby(cell_keys, dropna=False):
        group_cols = hp_cols if hp_cols else None
        if group_cols:
            sel = cell.groupby(group_cols, dropna=False)[select_metric].mean()
            best_hp = sel.idxmax()
            best_hp = best_hp if isinstance(best_hp, tuple) else (best_hp,)
            # NaN-safe match: a hyperparameter that a method does not use is logged as NaN, and
            # ``NaN == NaN`` is False in pandas, so compare with an explicit both-NaN clause.
            mask = np.logical_and.reduce([
                ((cell[c] == v) | (cell[c].isna().to_numpy() & _isnan(v)))
                for c, v in zip(group_cols, best_hp)])
            best = cell[mask]
            hp_dict = dict(zip(group_cols, best_hp))
        else:
            best = cell
            hp_dict = {}
        report = best[report_metric].to_numpy(dtype=float)
        mean, lo, hi = bootstrap_ci(report, alpha=alpha, seed=seed)
        row = dict(zip(cell_keys, cell_vals if isinstance(cell_vals, tuple) else (cell_vals,)))
        row.update(hp_dict)
        row.update(**{f"{report_metric}_mean": mean, "ci_lo": lo, "ci_hi": hi,
                      f"{select_metric}_sel": float(best[select_metric].mean()),
                      # n_seeds counts the seeds that actually contribute to the mean/CI
                      # (diverged seeds log NaN and are dropped by bootstrap_ci).
                      "n_seeds": int(np.isfinite(report).sum()), "n_configs": int(
                          cell.groupby(hp_cols, dropna=False).ngroups if hp_cols else 1)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(f"{report_metric}_mean", ascending=False).reset_index(
        drop=True)


# --------------------------------------------------------------------------------------------
# Budget-aware reporting: expected best performance vs. number of trials (Dodge et al. 2019)
# --------------------------------------------------------------------------------------------
def expected_max_performance(scores: Sequence[float], budgets: Sequence[int] | None = None,
                             n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Expected best-of-``n`` performance vs. budget ``n``, with a bootstrap band.

    Given the pool of per-trial scores from a random/quasi-random search, the expected maximum
    over ``n`` independent trials has the closed form (sampling with replacement)::

        E[max_n] = sum_i  v_(i) * [ (i/K)**n - ((i-1)/K)**n ]

    with ``v_(1) <= ... <= v_(K)`` the sorted scores. This is the Dodge et al. (2019) expected
    validation performance: it shows what a practitioner should expect from a method after ``n``
    tuning trials, making method comparisons *budget-fair*. The band is a percentile bootstrap
    over resampled trial pools. Returns ``(budgets, mean, lo, hi)`` arrays.
    """
    v = np.sort(np.asarray(scores, dtype=float))
    v = v[np.isfinite(v)]
    K = v.size
    if K == 0:
        raise ValueError("no scores to compute expected-max performance")
    if budgets is None:
        budgets = list(range(1, K + 1))
    budgets = np.asarray(list(budgets), dtype=int)

    def curve(sorted_v):
        k = sorted_v.size
        i = np.arange(1, k + 1)
        out = np.empty(len(budgets))
        for j, n in enumerate(budgets):
            w = (i / k) ** n - ((i - 1) / k) ** n  # P[ v_(i) is the max of n draws ]
            out[j] = float(np.dot(sorted_v, w))
        return out

    mean = curve(v)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(budgets)))
    for b in range(n_boot):
        boots[b] = curve(np.sort(rng.choice(v, size=K, replace=True)))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return budgets, mean, lo, hi


def per_config_scores(df, cell, score_metric: str = "best_val_acc",
                      cell_keys=("sam", "optimizer", "model", "dataset")) -> np.ndarray:
    """The per-configuration scores (seed-averaged ``score_metric``) for one cell -- the trial
    pool that feeds :func:`expected_max_performance`. Each sampled hyperparameter configuration
    is one trial, scored by its mean over seeds."""
    cell_keys = [k for k in cell_keys if k in df.columns and k in cell]
    mask = np.logical_and.reduce([df[k] == cell[k] for k in cell_keys]) if cell_keys else np.ones(
        len(df), bool)
    sub = df[mask]
    hp_cols = hparam_columns(sub)
    if not hp_cols:
        return sub[score_metric].to_numpy(dtype=float)
    return sub.groupby(hp_cols, dropna=False)[score_metric].mean().to_numpy(dtype=float)


# --------------------------------------------------------------------------------------------
# Marginal sensitivity (partial dependence) and Pareto fronts
# --------------------------------------------------------------------------------------------
def marginal_sensitivity(df, hp_col: str, metric: str = "best_val_acc", n_bins: int = 8,
                         log: bool | None = None, n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0):
    """Marginal effect of one hyperparameter on ``metric``, with bootstrap CIs per bin.

    For a continuous ``hp_col`` the values are split into ``n_bins`` quantile bins (on a log axis
    when ``log`` is true or auto-detected from a wide positive range); for a discrete column each
    distinct value is its own bin. Returns ``(centers, mean, lo, hi, counts)`` -- the data behind
    a sensitivity curve that reveals which hyperparameters a method is robust or brittle to.
    """
    x = df[hp_col].to_numpy()
    y = df[metric].to_numpy(dtype=float)
    finite = np.isfinite(y) & np.array([_is_num(v) for v in x])
    x, y = x[finite].astype(float), y[finite]
    if x.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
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
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _isnan(v) -> bool:
    return isinstance(v, float) and v != v
