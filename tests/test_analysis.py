"""Tests for the confidence-interval and selection machinery.

The headline correctness property here is that hyperparameter selection happens on the
*validation* metric and the *test* metric is only reported -- never selected upon.
"""
import json

import numpy as np
import pytest

from optframework import analysis as A


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# -- confidence intervals -------------------------------------------------------------------
def test_bootstrap_ci_brackets_mean_and_point_is_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.7, 0.05, size=40)
    point, lo, hi = A.bootstrap_ci(x, seed=0)
    assert abs(point - x.mean()) < 1e-9
    assert lo < point < hi
    assert hi - lo < 0.1                               # a tight-ish interval for 40 samples


def test_bootstrap_ci_degenerate_inputs():
    assert A.bootstrap_ci([0.5]) == (0.5, 0.5, 0.5)    # single value -> point interval
    p, lo, hi = A.bootstrap_ci([])
    assert np.isnan(p) and np.isnan(lo) and np.isnan(hi)


def test_normal_ci_matches_hand_computation():
    x = [0.6, 0.7, 0.8]
    mean, lo, hi, sem = A.normal_ci(x)
    assert abs(mean - 0.7) < 1e-9
    assert abs(sem - (np.std(x, ddof=1) / np.sqrt(3))) < 1e-9
    assert lo < mean < hi


# -- aggregation ----------------------------------------------------------------------------
def test_aggregate_seeds_groups_over_seed_and_keeps_hparam(tmp_path):
    p = tmp_path / "index.jsonl"
    rows = []
    for rho, base in [(0.05, 0.80), (0.1, 0.70)]:
        for seed in (0, 1, 2):
            rows.append(dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10",
                             seed=seed, **{"sam.rho": rho},
                             best_val_acc=base, test_acc_at_best_val=base + 0.01 * seed))
    _write(p, rows)
    out = A.aggregate_seeds(A.load(str(p)), metric="test_acc_at_best_val")
    assert len(out) == 2                                # one row per rho, pooled over 3 seeds
    assert set(out["count"]) == {3}
    assert "sam.rho" in out.columns
    assert {"ci_lo", "ci_hi", "mean", "sem"} <= set(out.columns)


# -- selection: the scientific crux ---------------------------------------------------------
def test_select_best_selects_on_val_not_test(tmp_path):
    """Config A wins on validation but loses on test; B is the opposite. A correct protocol
    selects A (highest val) and reports A's *test* number -- it must not chase B's higher test."""
    p = tmp_path / "index.jsonl"
    rows = []
    for seed in (0, 1, 2):
        # Config A: better validation, worse test.
        rows.append(dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"sam.rho": 0.05}, best_val_acc=0.90, test_acc_at_best_val=0.50))
        # Config B: worse validation, better test (the tempting-but-forbidden choice).
        rows.append(dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"sam.rho": 0.20}, best_val_acc=0.80, test_acc_at_best_val=0.70))
    _write(p, rows)
    best = A.select_best(A.load(str(p)))
    assert len(best) == 1
    row = best.iloc[0]
    assert row["sam.rho"] == 0.05                       # selected the validation winner
    assert abs(row["test_acc_at_best_val_mean"] - 0.50) < 1e-9   # reported ITS test, not 0.70
    assert row["n_configs"] == 2


def test_select_best_handles_methods_with_disjoint_hparams(tmp_path):
    """A tuned matrix logs every method's resolved hyperparameters, so a knob one method uses is
    NaN for another (e.g. sam.rho is NaN for mesa). Selection must still report each cell's test
    metric -- a regression guard for NaN-equality in the within-cell match."""
    p = tmp_path / "index.jsonl"
    rows = []
    for seed in (0, 1, 2):
        rows.append(dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"sam.rho": 0.05, "sam.reinforce": None}, best_val_acc=0.80,
                         test_acc_at_best_val=0.78))
        rows.append(dict(sam="mesa", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"sam.rho": None, "sam.reinforce": 0.3}, best_val_acc=0.82,
                         test_acc_at_best_val=0.81))
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    best = A.select_best(A.load(str(p)))
    assert len(best) == 2
    assert not best["test_acc_at_best_val_mean"].isna().any()   # both cells reported
    assert all(best["n_seeds"] == 3) and all(best["n_configs"] == 1)
    mesa = best[best["sam"] == "mesa"].iloc[0]
    assert abs(mesa["test_acc_at_best_val_mean"] - 0.81) < 1e-9


def test_select_best_no_hparams_still_reports(tmp_path):
    p = tmp_path / "index.jsonl"
    _write(p, [dict(sam="erm", optimizer="adamw", model="cnn", dataset="cifar10", seed=s,
                    best_val_acc=0.8, test_acc_at_best_val=0.75) for s in (0, 1, 2)])
    best = A.select_best(A.load(str(p)))
    assert len(best) == 1 and abs(best.iloc[0]["test_acc_at_best_val_mean"] - 0.75) < 1e-9


# -- expected-max performance (Dodge et al. 2019) -------------------------------------------
def test_expected_max_is_monotone_and_bounded():
    pool = [0.5, 0.6, 0.7, 0.8]
    budgets, mean, lo, hi = A.expected_max_performance(pool, budgets=[1, 2, 4, 8, 16])
    assert abs(mean[0] - np.mean(pool)) < 1e-9          # best-of-1 == mean of the pool
    assert np.all(np.diff(mean) >= -1e-12)              # non-decreasing in budget
    assert mean[-1] <= max(pool) + 1e-9                 # never exceeds the best trial
    assert np.all(lo <= mean) and np.all(mean <= hi)


def test_expected_max_requires_scores():
    with pytest.raises(ValueError):
        A.expected_max_performance([])


def test_per_config_scores_averages_over_seeds(tmp_path):
    p = tmp_path / "index.jsonl"
    rows = []
    for rho in (0.05, 0.1, 0.2):
        for seed in (0, 1):
            rows.append(dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10",
                             seed=seed, **{"sam.rho": rho}, best_val_acc=rho))  # val == rho here
    _write(p, rows)
    df = A.load(str(p))
    scores = A.per_config_scores(df, {"sam": "sam", "optimizer": "adamw"}, score_metric="best_val_acc")
    assert sorted(np.round(scores, 4)) == [0.05, 0.1, 0.2]   # one score per config (seed-averaged)


# -- marginal sensitivity & pareto ----------------------------------------------------------
def test_marginal_sensitivity_discrete_and_continuous():
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 200
    rho = 10 ** rng.uniform(-3, 0, n)
    df = pd.DataFrame({"sam.rho": rho, "best_val_acc": 0.8 - 0.1 * (np.log10(rho) + 1.5) ** 2
                       + rng.normal(0, 0.01, n)})
    centers, mean, lo, hi, counts = A.marginal_sensitivity(df, "sam.rho", metric="best_val_acc")
    assert len(centers) >= 4 and np.all(counts > 0)
    assert np.all(lo <= mean) and np.all(mean <= hi)


def test_pareto_front_selects_efficient_points():
    import pandas as pd

    # (cost, acc): C dominates B; the frontier is the low-cost/high-acc staircase.
    df = pd.DataFrame({"name": ["A", "B", "C", "D"],
                       "cost": [1.0, 2.0, 2.0, 4.0],
                       "acc": [0.5, 0.6, 0.7, 0.8]})
    front = A.pareto_front(df, "cost", "acc")
    assert list(front["name"]) == ["A", "C", "D"]      # B is dominated by C (same cost, higher acc)


def test_rank_cells_ties_orients_and_puts_a_diverged_cell_last():
    import math

    from optframework import analysis as A

    # accuracy: higher is better; two bit-identical cells share their average rank
    assert list(A.rank_cells([0.9, 0.8, 0.8])) == [1.0, 2.5, 2.5]
    # perplexity: lower is better; a cell whose seeds all diverged (NaN mean) ranks last
    # instead of turning the whole group into NaN
    r = A.rank_cells([15.0, math.nan, 14.0], lower_is_better=True)
    assert list(r) == [2.0, 3.0, 1.0]
    assert list(A.rank_cells([0.5, math.nan], lower_is_better=False)) == [1.0, 2.0]
