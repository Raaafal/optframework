"""Figure tests that look at what is drawn, not only at whether a file appears: the figure
is captured before it is saved and its marks, labels and annotations are checked."""
import json

import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Rectangle

from optframework import analysis as A
from optframework import plots


@pytest.fixture
def captured(monkeypatch):
    figs = []

    def keep(fig, out):
        figs.append(fig)
        return out + ".png"

    monkeypatch.setattr(plots, "_save", keep)
    yield figs
    for f in figs:
        plots.plt.close(f)


def _headline(rows_per_cell=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sam, base in (("erm", 0.70), ("sam", 0.72), ("mesa", 0.69)):
        for opt, shift in (("adamw", 0.0), ("soap", 0.03)):
            for s in range(rows_per_cell):
                rows.append(dict(run_id=f"{sam}{opt}{s}", sam=sam, optimizer=opt, model="cnn",
                                 dataset="cifar10", seed=s, best_val_acc=base + shift,
                                 test_acc_at_best_val=base + shift + rng.normal(0, 0.002),
                                 total_train_flops=1e12 * (2.0 if sam == "sam" else 1.0),
                                 final_hessian_lambda_max=float(rng.uniform(1, 5))))
    return pd.DataFrame(rows)


def test_heatmap_prints_every_cell_and_boxes_the_best(captured):
    df = _headline()
    plots.headline_heatmap(df, out="x", dataset="cifar10")
    ax = captured[0].axes[0]
    texts = {t.get_text() for t in ax.texts}
    best = A.select_best(df)
    for _, r in best.iterrows():
        assert f"{100 * r['test_acc_at_best_val_mean']:.1f}" in texts
    boxes = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_edgecolor()[:3] == (1, 0, 0)]
    assert len(boxes) == 1
    top = best.iloc[0]                                   # SAM on SOAP has the highest mean
    sams = [s for s in plots.METHOD_ORDER if s in set(best["sam"])]
    opts = [o for o in plots.OPT_ORDER if o in set(best["optimizer"])]
    assert boxes[0].get_xy() == (opts.index(top["optimizer"]) - 0.5, sams.index(top["sam"]) - 0.5)


def test_pareto_whiskers_are_the_seed_intervals_and_only_the_front_is_labelled(captured):
    df = _headline()
    plots.pareto(df, out="x", model="cnn", dataset="cifar10")
    ax = captured[0].axes[0]
    best = A.select_best(df, extra_means=["total_train_flops"])
    front = A.pareto_front(best.assign(m=best["test_acc_at_best_val_mean"]),
                           "total_train_flops_mean", "m")
    labels = {t.get_text() for t in ax.texts}
    expected = {f"{plots.disp(r['sam'])}/{plots.disp(r['optimizer'])}" for _, r in front.iterrows()}
    assert expected <= labels and len(labels & {f"{plots.disp(s)}/{plots.disp(o)}"
                                                for s in ("erm", "sam", "mesa")
                                                for o in ("adamw", "soap")}) == len(expected)
    spans = sorted(round(float(seg[1][1] - seg[0][1]), 9) for coll in ax.collections
                   for seg in coll.get_segments() if len(seg) == 2 and seg[0][0] == seg[1][0])
    widths = sorted(round(float(h - lo), 9) for lo, h in zip(best["ci_lo"], best["ci_hi"]))
    assert spans == widths


def test_lr_curve_stars_the_best_mean(captured):
    rng = np.random.default_rng(0)
    rows = [dict(sam="erm", optimizer="adamw", model="cnn", dataset="cifar10", seed=s,
                 **{"optimizer.lr": lr}, best_val_acc=0.5,
                 test_acc_at_best_val=0.8 - (np.log10(lr) + 2.5) ** 2 / 10 + rng.normal(0, 1e-3))
            for lr in np.geomspace(1e-4, 1e-1, 7) for s in range(3)]
    df = pd.DataFrame(rows)
    plots.lr_sensitivity(df, out="x")
    ax = captured[0].axes[0]
    stars = [ln for ln in ax.lines if ln.get_marker() == "*"]
    agg = A.aggregate_seeds(df)
    assert len(stars) == 1
    assert stars[0].get_xdata()[0] == agg.loc[agg["mean"].idxmax(), "optimizer.lr"]


def test_expected_performance_draws_erm_flat_at_its_seed_mean(captured):
    rows = [dict(sam="erm", optimizer="adamw", model="cnn", dataset="cifar10", seed=s,
                 best_val_acc=v) for s, v in enumerate([0.60, 0.70, 0.80])]
    rows += [dict(sam="sam", optimizer="adamw", model="cnn", dataset="cifar10", seed=0,
                  best_val_acc=v, **{"sam.rho": r}) for r, v in ((0.01, 0.5), (0.1, 0.9))]
    plots.expected_performance(pd.DataFrame(rows), out="x", optimizer="adamw")
    ax = captured[0].axes[0]
    flat = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
    assert len(flat) == 1 and np.allclose(flat[0].get_ydata(), 0.70)
    assert any("one configuration" in t.get_text() for t in ax.get_legend().get_texts())


def test_sharpness_figure_reports_what_it_left_out(captured):
    df = _headline()
    df.loc[0, "test_acc_at_best_val"] = 0.10            # one diverged run
    plots.sharpness_generalization(df, out="x", model="cnn", dataset="cifar10")
    ax = captured[0].axes[0]
    assert any("1 diverged run(s)" in t.get_text() for t in ax.texts)


def test_dynamics_stars_whole_epochs_of_best_validation_accuracy(captured, tmp_path):
    # Three runs that select epochs 2, 3 and 3: the old star sat at their mean epoch, 2.67.
    curves = {"r0": ([0.30, 0.40, 0.35], [20.0, 15.0, 16.0]),
              "r1": ([0.30, 0.32, 0.45], [21.0, 19.0, 14.0]),
              "r2": ([0.30, 0.32, 0.45], [22.0, 17.0, 15.0])}
    for rid, (val, ppl) in curves.items():
        with open(tmp_path / f"{rid}.jsonl", "w") as f:
            for v, p in zip(val, ppl):
                f.write(json.dumps({"val_acc": v, "test_ppl": p}) + "\n")
    df = pd.DataFrame([dict(run_id=rid, sam="erm", optimizer="adamw", model="gpt2",
                            dataset="wikitext103", seed=i,
                            __source__=str(tmp_path / "index.jsonl"))
                       for i, rid in enumerate(curves)])
    plots.generalization_dynamics(df, out="x", optimizer="adamw")
    ax = captured[0].axes[0]
    stars = sorted((ln for ln in ax.lines if ln.get_marker() == "*"), key=lambda ln: ln.get_xdata()[0])
    # one star per selected epoch, on the seed-mean curve, sized by the share of runs
    assert [float(ln.get_xdata()[0]) for ln in stars] == [2.0, 3.0]
    assert [ln.get_ydata()[0] for ln in stars] == pytest.approx([17.0, 15.0])
    assert stars[0].get_markersize() < stars[1].get_markersize()
    assert list(ax.get_xticks()) == [1, 2, 3]             # whole epochs only, no extra column
    assert any("best validation accuracy" in t.get_text() for t in ax.get_legend().get_texts())


@pytest.mark.parametrize("model, noted", [("gpt2", True), ("gpt2-medium", False)])
def test_dynamics_notes_zero_width_bands_on_the_124m_figure_only(captured, tmp_path, model, noted):
    # two seeds logging the same perplexity at epoch 2: a zero-width band there
    for rid, ppl in (("r0", [20.0, 15.0]), ("r1", [21.0, 15.0])):
        with open(tmp_path / f"{rid}.jsonl", "w") as f:
            for v, p in zip([0.3, 0.4], ppl):
                f.write(json.dumps({"val_acc": v, "test_ppl": p}) + "\n")
    df = pd.DataFrame([dict(run_id=rid, sam="erm", optimizer="adamw", model=model,
                            dataset="wikitext103", seed=i, __source__=str(tmp_path / "index.jsonl"))
                       for i, rid in enumerate(("r0", "r1"))])
    plots.generalization_dynamics(df, out="x", model=model, optimizer="adamw")
    texts = [t.get_text() for t in captured[0].axes[0].texts]
    assert any("zero-width band" in t for t in texts) == noted


def test_rank_summary_labels_the_mean_ranks(captured):
    df = pd.concat([_headline(seed=k).assign(dataset=ds) for k, ds in enumerate(["cifar10", "mnist"])])
    plots.rank_summary(df, out="x", by="sam")
    ax = captured[0].axes[0]
    table = A.rank_table(A.select_best(df), "sam", ["model", "dataset", "optimizer"],
                         "test_acc_at_best_val")
    printed = sorted(t.get_text().strip() for t in ax.texts)
    assert printed == sorted(plots._fmt2(v[0]) for v in table.values())
