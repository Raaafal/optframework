"""Regression tests for the statistics, tables and figures: seed CIs, configuration selection,
expected performance, ranks, aggregation and the figure helpers."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from optframework import analysis as A
from optframework import plots
from optframework.aggregate import _main as aggregate_main
from optframework.aggregate import aggregate


def _rows(**common):
    def row(**kw):
        r = {"run_id": f"r{row.n}", "sam": "sam", "optimizer": "adamw", "model": "cnn",
             "dataset": "cifar10", "seed": 0, "epochs": 5, "best_val_acc": 0.5,
             "test_acc_at_best_val": 0.5, **common}
        r.update(kw)
        row.n += 1
        return r
    row.n = 0
    return row


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(path)


# -- seed confidence intervals ----------------------------------------------------------------
def test_seed_ci_is_student_t_by_default():
    x = [0.70, 0.72, 0.75]
    mean, lo, hi = A.seed_ci(x)
    half = student_t.ppf(0.975, 2) * np.std(x, ddof=1) / np.sqrt(3)
    assert mean == pytest.approx(np.mean(x))
    assert (lo, hi) == pytest.approx((np.mean(x) - half, np.mean(x) + half))
    assert A.seed_ci(x, method="bootstrap") == A.bootstrap_ci(x)
    with pytest.raises(ValueError):
        A.seed_ci(x, method="bca")


def test_seed_ci_drops_diverged_seeds_and_collapses_for_one():
    assert A.seed_ci([0.5, float("nan")]) == (0.5, 0.5, 0.5)
    assert all(np.isnan(A.seed_ci([float("nan")])))


def test_t_interval_covers_about_95_percent_at_three_seeds():
    rng = np.random.default_rng(0)
    cover = sum(lo <= 0.0 <= hi for _, lo, hi in (A.seed_ci(rng.normal(size=3))
                                                   for _ in range(2000)))
    assert 0.93 < cover / 2000 < 0.97
    boot = sum(lo <= 0.0 <= hi for _, lo, hi in (A.seed_ci(rng.normal(size=3), method="bootstrap",
                                                            n_boot=400) for _ in range(400)))
    assert boot / 400 < 0.85                           # why the bootstrap is not the default


def test_select_best_reports_t_intervals_and_run_counts(tmp_path):
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl", [
        row(seed=0, test_acc_at_best_val=0.70), row(seed=1, test_acc_at_best_val=0.72),
        row(seed=2, test_acc_at_best_val=float("nan"))]))
    best = A.select_best(df)
    r = best.iloc[0]
    assert (r["ci_lo"], r["ci_hi"]) == pytest.approx(A.seed_ci([0.70, 0.72])[1:])
    assert (r["n_seeds"], r["n_runs"]) == (2, 3)


# -- configuration selection --------------------------------------------------------------------
def test_select_best_with_a_sole_tuple_valued_hyperparameter(tmp_path):
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl", [
        row(seed=s, best_val_acc=0.6, test_acc_at_best_val=0.60, **{"optimizer.betas": [0.9, 0.9]})
        for s in range(2)] + [
        row(seed=s, best_val_acc=0.7, test_acc_at_best_val=0.65, **{"optimizer.betas": [0.9, 0.99]})
        for s in range(2)]))
    best = A.select_best(df)
    assert best.iloc[0]["optimizer.betas"] == (0.9, 0.99)
    assert best.iloc[0]["test_acc_at_best_val_mean"] == pytest.approx(0.65)
    assert best.iloc[0]["n_seeds"] == 2


def test_select_best_order_is_deterministic_for_ties(tmp_path):
    row = _rows()
    rows = [row(sam=m, seed=s, test_acc_at_best_val=0.5) for m in ("sam", "erm", "mesa")
            for s in range(2)]
    a = A.select_best(A.load(_write(tmp_path / "a.jsonl", rows)))
    b = A.select_best(A.load(_write(tmp_path / "b.jsonl", rows[::-1])))
    assert list(a["sam"]) == list(b["sam"]) == ["erm", "mesa", "sam"]   # ties keep cell order


def test_protocol_settings_separate_configurations(tmp_path):
    """Runs that differ only in epochs are two configurations, not six seeds of one."""
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl",
                       [row(seed=s, epochs=5, best_val_acc=0.5) for s in range(3)]
                       + [row(seed=s, epochs=50, best_val_acc=0.8, test_acc_at_best_val=0.8)
                          for s in range(3)]))
    best = A.select_best(df)
    assert best.iloc[0]["epochs"] == 50 and best.iloc[0]["n_seeds"] == 3
    assert best.iloc[0]["n_configs"] == 2
    agg = A.aggregate_seeds(df)
    assert len(agg) == 2 and set(agg["count"]) == {3}


# -- expected performance ------------------------------------------------------------------------
def test_erm_is_one_configuration_not_one_trial_per_seed(tmp_path):
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl",
                       [row(sam="erm", seed=s, best_val_acc=v) for s, v in enumerate([0.5, 0.6, 0.7])]
                       + [row(sam="sam", seed=0, best_val_acc=0.4, **{"sam.rho": r})
                          for r in (0.01, 0.1)]))
    erm = A.per_config_scores(df, {"sam": "erm"})
    assert erm.tolist() == pytest.approx([0.6])       # the seed mean, one trial
    assert sorted(A.per_config_scores(df, {"sam": "sam"})) == pytest.approx([0.4, 0.4])
    out = plots.expected_performance(df, out=str(tmp_path / "ev"), optimizer="adamw")
    assert out and os.path.exists(out)


# -- marginal sensitivity -----------------------------------------------------------------------
def test_marginal_sensitivity_reads_integer_and_tuple_columns():
    df = pd.DataFrame({"sam.k": np.array([2, 2, 5, 5], dtype=np.int64),
                       "optimizer.betas": [(0.9, 0.9), (0.9, 0.9), (0.95, 0.95), (0.95, 0.95)],
                       "best_val_acc": [0.5, 0.6, 0.7, 0.8]})
    c, m, lo, hi, n = A.marginal_sensitivity(df, "sam.k")
    assert c.tolist() == [2.0, 5.0] and m.tolist() == pytest.approx([0.55, 0.75])
    c, m, lo, hi, n = A.marginal_sensitivity(df, "optimizer.betas")
    assert c.dtype == object and list(c) == [(0.9, 0.9), (0.95, 0.95)]
    assert n.tolist() == [2, 2]


def test_partial_dependence_draws_tuple_and_integer_panels(tmp_path):
    rng = np.random.default_rng(0)
    rows = [{"sam": "erm", "optimizer": "soap", "model": "cnn", "dataset": "cifar10", "seed": 0,
             "optimizer.lr": float(lr), "optimizer.weight_decay": 0.01,
             "optimizer.precondition_frequency": int(pf), "optimizer.betas": list(b),
             "best_val_acc": float(rng.uniform(0.5, 0.8))}
            for lr, pf, b in zip(np.geomspace(1e-3, 1e-2, 12), [1, 2, 5, 10] * 3,
                                 [(0.9, 0.9), (0.95, 0.95), (0.99, 0.99)] * 4)]
    path = _write(tmp_path / "i.jsonl", rows)
    out = plots.partial_dependence(A.load(path), out=str(tmp_path / "pd"), target="optimizer",
                                   name="soap")
    assert out and os.path.exists(out)


# -- ranks ---------------------------------------------------------------------------------------
def _best_for_ranks(values):
    """select_best-like rows: one cell per (sam, optimizer) with the given means."""
    rows = []
    for (sam, opt), v in values.items():
        rows.append({"sam": sam, "optimizer": opt, "model": "cnn", "dataset": "cifar10",
                     "test_acc_at_best_val_mean": v})
    return pd.DataFrame(rows)


def test_rank_table_ranks_a_diverged_cell_last():
    best = _best_for_ranks({("erm", "adamw"): 0.7, ("sam", "adamw"): float("nan"),
                            ("erm", "sgd"): 0.6, ("sam", "sgd"): 0.65})
    table = A.rank_table(best, "sam", ["model", "dataset", "optimizer"], "test_acc_at_best_val")
    assert table["erm"][0] == pytest.approx(1.5) and table["sam"][0] == pytest.approx(1.5)
    assert all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in table.values())


def test_rank_summary_draws_the_rank_table_intervals(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    rows = [{"sam": sam, "optimizer": opt, "model": "cnn", "dataset": ds, "seed": s,
             "best_val_acc": 0.5, "test_acc_at_best_val": float(rng.uniform(0.5, 0.9))}
            for sam in ("erm", "sam", "mesa") for opt in ("adamw", "sgd")
            for ds in ("cifar10", "mnist") for s in range(2)]
    df = A.load(_write(tmp_path / "i.jsonl", rows))
    best = A.select_best(df)
    expected = A.rank_table(best, "sam", ["model", "dataset", "optimizer"], "test_acc_at_best_val")
    drawn = []
    real = plots.plt.Axes.plot

    def spy(ax, *args, **kw):
        if len(args) >= 2 and len(args[0]) == 2 and kw.get("marker") == "|":
            drawn.append(tuple(args[0]))
        return real(ax, *args, **kw)

    monkeypatch.setattr(plots.plt.Axes, "plot", spy)
    assert plots.rank_summary(df, out=str(tmp_path / "rk"), by="sam")
    assert sorted(drawn) == pytest.approx(sorted((v[1], v[2]) for v in expected.values()))


# -- aggregate ----------------------------------------------------------------------------------
def test_aggregate_keeps_hyperparameter_settings_apart(tmp_path):
    row = _rows()
    path = _write(tmp_path / "i.jsonl",
                  [row(seed=s, test_acc_at_best_val=0.5, **{"sam.rho": 0.05}) for s in range(2)]
                  + [row(seed=s, test_acc_at_best_val=0.7, **{"sam.rho": 0.5}) for s in range(2)])
    out = aggregate(path)
    assert len(out) == 2 and list(out["count"]) == [2, 2]
    assert out.iloc[0]["sam.rho"] == 0.5                 # best first
    assert {"ci_lo", "ci_hi"} <= set(out.columns)


def test_aggregate_sorts_perplexity_ascending_and_tolerates_a_torn_line(tmp_path):
    row = _rows()
    path = tmp_path / "i.jsonl"
    _write(path, [row(seed=0, sam="sam", test_ppl_at_best_val=20.0),
                  row(seed=0, sam="erm", test_ppl_at_best_val=18.0)])
    with open(path, "a") as f:
        f.write('{"run_id": "torn", "sam"')
    out = aggregate(str(path), metric="test_ppl_at_best_val")
    assert list(out["sam"]) == ["erm", "sam"]


def test_aggregate_command_line(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        aggregate_main(["--help"])
    assert e.value.code == 0 and "index.jsonl" in capsys.readouterr().out
    row = _rows()
    path = _write(tmp_path / "i.jsonl", [row(seed=s) for s in range(2)])
    assert aggregate_main([path]) == 0
    assert "ci_lo" in capsys.readouterr().out


# -- figure helpers -------------------------------------------------------------------------------
def test_pareto_cost_is_the_selected_configurations(tmp_path):
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl", [
        row(seed=s, best_val_acc=0.9, total_train_flops=1e12, **{"sam.rho": 0.05}) for s in range(2)]
        + [row(seed=s, best_val_acc=0.1, total_train_flops=9e12, **{"sam.rho": 0.5})
           for s in range(2)]))
    best = A.select_best(df, extra_means=["total_train_flops"])
    assert best.iloc[0]["total_train_flops_mean"] == pytest.approx(1e12)
    assert plots.pareto(df, out=str(tmp_path / "p"))


def test_diverged_fence_keeps_the_best_runs():
    sub = pd.DataFrame({"acc": [0.70, 0.71, 0.72, 0.71, 0.70, 0.95, 0.96, 0.10, float("nan")]})
    kept, dropped = plots._drop_diverged(sub, "acc", lower_is_better=False)
    assert 0.95 in set(kept["acc"]) and 0.96 in set(kept["acc"])     # the best stay
    assert 0.10 not in set(kept["acc"]) and dropped == 2             # the diverged go
    ppl = pd.DataFrame({"ppl": [14.0, 14.1, 14.2, 14.1, 13.0, 400.0]})
    kept, dropped = plots._drop_diverged(ppl, "ppl", lower_is_better=True)
    assert 13.0 in set(kept["ppl"]) and dropped == 1


def test_dynamics_selection_keeps_each_runs_whole_epoch():
    val = [[0.30, 0.40, 0.35], [0.30, 0.32, 0.45], [0.30, 0.50, 0.50]]
    ppl = [[20.0, 15.0, 16.0], [21.0, 19.0, 14.0], [22.0, 17.0, 15.0]]
    # each run's own epoch of best validation accuracy (the first on a tie), never their mean
    assert plots._selected_epochs(val, ppl).tolist() == [2, 3, 2]


def test_figures_can_be_written_as_pdf_only(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "FORMATS", (".pdf",))
    row = _rows()
    df = A.load(_write(tmp_path / "i.jsonl", [row(seed=s, total_train_flops=1e12) for s in range(2)]))
    out = plots.pareto(df, out=str(tmp_path / "p"))
    assert out.endswith(".pdf") and not os.path.exists(str(tmp_path / "p.png"))
