"""Tests for the confidence-interval and selection machinery.

The headline correctness property here is that hyperparameter selection happens on the
*validation* metric and the *test* metric is only reported -- never selected upon.
"""
import itertools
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


# -- expected-max performance (Dodge et al. 2019; unbiased estimator of Tang et al. 2020) ----
@pytest.mark.parametrize("unbiased,budgets", [(True, [1, 2, 3, 4]), (False, [1, 2, 4, 8, 16])])
def test_expected_max_is_monotone_and_bounded(unbiased, budgets):
    pool = [0.5, 0.6, 0.7, 0.8]
    budgets, mean, lo, hi = A.expected_max_performance(pool, budgets=budgets, unbiased=unbiased)
    assert abs(mean[0] - np.mean(pool)) < 1e-9          # best-of-1 == mean of the pool
    assert np.all(np.diff(mean) >= -1e-12)              # non-decreasing in budget
    assert mean[-1] <= max(pool) + 1e-9                 # never exceeds the best trial
    assert np.all(lo <= mean) and np.all(mean <= hi)
    if unbiased:
        assert abs(mean[-1] - max(pool)) < 1e-12        # best of all K trials == the best trial


@pytest.mark.parametrize("pool", [list(np.random.default_rng(1).random(7)),
                                  [0.2, 0.2, 0.5, 0.5, 0.9], [0.0, 0.0, 1.0], [0.7]],
                         ids=["random", "ties", "lowest-tie", "one-score"])
def test_both_estimators_match_brute_force(pool):
    # Tang et al.'s U-statistic averages the best score over every n-subset of the pool; Dodge et
    # al.'s form averages it over every n-tuple drawn with replacement. For n > 1 the second is
    # strictly lower unless every score ties.
    K = len(pool)
    _, u, _, _ = A.expected_max_performance(pool, n_boot=10)
    _, d, _, _ = A.expected_max_performance(pool, n_boot=10, unbiased=False)
    for n in range(1, K + 1):
        assert abs(u[n - 1] - np.mean([max(c) for c in itertools.combinations(pool, n)])) < 1e-12
        tuples = itertools.product(pool, repeat=n)
        assert abs(d[n - 1] - np.mean([max(c) for c in tuples])) < 1e-12
        if n > 1:
            assert d[n - 1] < u[n - 1] - 1e-9


def test_dodge_estimator_keeps_its_closed_form():
    # [1, 1, 5] at n = 2: weights 1/9, 3/9, 5/9 on the sorted scores, so (1 + 3 + 25) / 9.
    _, d, _, _ = A.expected_max_performance([1, 5, 1], budgets=[2], n_boot=1, unbiased=False)
    assert abs(d[0] - 29 / 9) < 1e-12


@pytest.mark.parametrize("unbiased,budgets", [(True, [1, 2, 3, 5]), (False, [1, 2, 3])])
def test_expected_max_band_is_the_percentile_bootstrap_of_the_estimate(unbiased, budgets):
    # Rebuild the band from the same draws: resample the sorted pool with replacement, estimate
    # each budget by brute force, take the 2.5th and 97.5th percentiles.
    pool, n_boot, seed = np.random.default_rng(4).random(5), 200, 7
    _, mean, lo, hi = A.expected_max_performance(pool, budgets=budgets, n_boot=n_boot, seed=seed,
                                                 unbiased=unbiased)

    def estimate(s, n):
        draws = itertools.combinations(s, n) if unbiased else itertools.product(s, repeat=n)
        return np.mean([max(c) for c in draws])

    v, rng = np.sort(pool), np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.choice(v, size=v.size, replace=True)  # one resampled pool for every budget
        boots.append([estimate(s, n) for n in budgets])
    ref_lo, ref_hi = np.percentile(boots, [2.5, 97.5], axis=0)
    assert np.allclose(lo, ref_lo, rtol=0, atol=1e-12)
    assert np.allclose(hi, ref_hi, rtol=0, atol=1e-12)
    assert np.all(lo < hi)
    if unbiased:
        assert hi[-1] == mean[-1]  # at n = K a resampled pool's best never exceeds the pool's


def test_expected_max_ignores_non_finite_scores():
    a = A.expected_max_performance([np.nan, 0.2, np.inf, 0.4, -np.inf], n_boot=50)
    b = A.expected_max_performance([0.2, 0.4], n_boot=50)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_unbiased_expected_max_is_unbiased_and_dodge_is_biased_low():
    # Exact expectation over every i.i.d. sample of K=3 scores from {0, 1, 2}: the unbiased
    # estimator averages to the true E[max of n draws]; Dodge et al.'s falls short (Tang et al.,
    # Theorem 1) and never exceeds it on any sample.
    support, K = [0.0, 1.0, 2.0], 3
    samples = list(itertools.product(support, repeat=K))
    for n in (2, 3):
        truth = np.mean([max(t) for t in itertools.product(support, repeat=n)])
        u = [A.expected_max_performance(s, budgets=[n], n_boot=1)[1][0] for s in samples]
        d = [A.expected_max_performance(s, budgets=[n], n_boot=1, unbiased=False)[1][0]
             for s in samples]
        assert abs(np.mean(u) - truth) < 1e-12
        assert np.mean(d) < truth - 0.05
        assert all(di <= ui + 1e-12 for di, ui in zip(d, u))


def test_unbiased_expected_max_handles_large_pools_and_rejects_budgets_beyond_the_pool():
    pool = np.random.default_rng(2).random(3000)
    _, mean, _, _ = A.expected_max_performance(pool, budgets=[1, 1500, 3000], n_boot=2)
    assert np.all(np.isfinite(mean))
    assert abs(mean[0] - pool.mean()) < 1e-12 and abs(mean[-1] - pool.max()) < 1e-12
    with pytest.raises(ValueError, match="pool size"):
        A.expected_max_performance(pool[:4], budgets=[5])
    with pytest.raises(ValueError, match=">= 1"):
        A.expected_max_performance(pool[:4], budgets=[0])
    with pytest.raises(ValueError, match="whole numbers"):
        A.expected_max_performance(pool[:4], budgets=[1.5])
    with pytest.raises(ValueError, match="n_boot"):
        A.expected_max_performance(pool[:4], n_boot=0)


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
