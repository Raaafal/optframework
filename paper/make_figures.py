"""Regenerate the manuscript's figures from the committed run records.

Run from the repository root::

    python paper/make_figures.py

The figures in ``paper/figures`` are drawn with :mod:`optframework.plots` -- the same functions,
colours and markers that ``python hpsearch.py figures`` uses for ``results*/figures`` -- once more
at the size they are printed at. That matters: ``\\includegraphics[width=...]`` rescales a figure,
and the lettering shrinks with it, so a figure drawn 12.6 in wide and printed 5.4 in wide loses more
than half its type size. Drawing at the printed width keeps every label at its intended size.

The manuscript includes the vector ``.pdf`` files. Each figure is also written as a ``.png`` (at the
style's 220 dpi) beside its PDF, from the same matplotlib figure, so the tracked PNG copies never
go stale.

Two figures are edited after :mod:`optframework.plots` has drawn them, here rather than in the
package (whose line and test counts the paper quotes): Fig. 2 loses the title and the footer that
``plots.headline_heatmap`` writes into the image (the caption says both) and gains, in each panel,
the pooled seed standard deviation of its non-SGD cells; Fig. 3 is drawn by :func:`fig3_step_time`
below, from the supplementary vision run and its step timings.

The printed widths below follow ``elsarticle``'s ``\\linewidth`` of 390 pt = 5.417 in.
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
import matplotlib.text  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from optframework import analysis as A  # noqa: E402
from optframework import plots  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
LINEWIDTH_IN = 390.0 / 72.27          # elsarticle \linewidth, in inches

VISION = os.path.join(ROOT, "results", "headline", "index.jsonl")
LANGUAGE = os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl")
SUPPLEMENTARY = os.path.join(ROOT, "results_supplementary", "headline", "index.jsonl")
STEP_TIMES = os.path.join(ROOT, "results_supplementary", "timing", "timing.jsonl")
ACC = "test_acc_at_best_val"
PPL = "test_ppl_at_best_val"
NON_SGD = ("adamw", "soap", "kl-soap", "kl-shampoo")


def _capture(draw):
    """Call ``draw`` with ``plots._save`` replaced, and return the figure it would have saved."""
    got = {}
    orig = plots._save
    plots._save = lambda fig, out: got.setdefault("fig", fig) and out
    try:
        draw()
    finally:
        plots._save = orig
    return got["fig"]


def pooled_seed_sd(path=LANGUAGE):
    """Per GPT-2 size, the pooled relative seed standard deviation of the non-SGD cells, in percent of
    the cell mean: the root of the mean, over the cells, of each cell's seed variance (n - 1) over its
    squared mean, each cell weighted by its degrees of freedom (n - 1), as a pooled variance is. Every
    seed of each cell counts (3, or 5 in the ten supplemented 774M cells), so the weights differ at
    774M only: 1.5% there, against 1.35% for the unweighted mean that an earlier version of the
    figure printed as 1.3%. ``paper/verify_claims.py`` (``fig2_seed_sd``) recomputes the same three
    numbers."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = {}
    for model in ("gpt2", "gpt2-medium", "gpt2-large"):
        cells = collections.defaultdict(list)
        for r in rows:
            if r["model"] == model and r["optimizer"] in NON_SGD:
                cells[(r["optimizer"], r["sam"])].append(r[PPL])
        df = np.array([len(v) - 1 for v in cells.values()], dtype=float)
        rel = np.array([np.var(v, ddof=1) / np.mean(v) ** 2 for v in cells.values()])
        out[model] = 100 * math.sqrt(float((df * rel).sum() / df.sum()))
    return out


def fig2_heatmap(lm):
    """Fig. 2: the language matrix, one stacked panel per GPT-2 size, without the in-image title and
    footer (the caption carries both), and with each panel's pooled seed SD under its panel title.
    The three panels are stacked, not placed side by side: across 5.4 in, three panels of five
    optimizer columns leave each printed perplexity roughly 3 pt tall."""
    import matplotlib.pyplot as plt
    fig = _capture(lambda: plots.headline_heatmap(
        lm, out="unused", dataset="wikitext103", metric=PPL, lower_is_better=True,
        as_percent=False, layout="column", figsize=(LINEWIDTH_IN, 6.2)))
    if fig._suptitle is not None:                      # "Tuned test perplexity on WikiText-103 (...)"
        fig._suptitle.remove()
        fig._suptitle = None
    if getattr(fig, "_supxlabel", None) is not None:   # "color normalized within each model panel; ..."
        fig._supxlabel.remove()
        fig._supxlabel = None
    sd = pooled_seed_sd()
    titles = {plots.disp(m): m for m in sd}
    done = 0
    for ax in fig.axes:
        model = titles.get(ax.get_title())
        if model is None:                              # a colour bar
            continue
        # The panel title is lifted by one line of the note's size, and the note set in the gap,
        # inside the axes' layout box so that constrained_layout keeps it clear of the panel above.
        fs = plt.rcParams["legend.fontsize"] * 0.9
        ax.set_title(ax.get_title(), fontsize=ax.title.get_fontsize(), pad=4 + 1.25 * fs)
        ax.annotate(f"pooled seed SD of the non-SGD cells: {sd[model]:.1f}% of the cell mean",
                    xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fs, color="0.25")
        done += 1
    assert done == 3, f"found {done} of the three model panels"
    # The colour bars' label: "(val-selected)" is the package's shorthand, which the paper does not use.
    relabelled = 0
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text() == "test perplexity (val-selected)":
            t.set_text("test perplexity")
            relabelled += 1
    assert relabelled == 1, f"relabelled {relabelled} colour-bar labels"
    return plots._save(fig, os.path.join(OUT, "llm_heatmap_wikitext103"))


def _cells(df, cost):
    """The 35 cells of ResNet/CIFAR-10 at their validation-selected configuration, and their front."""
    sub = df[(df["model"] == "resnet") & (df["dataset"] == "cifar10")]
    best = A.select_best(sub, report_metric=ACC, extra_means=[cost])
    best = best.assign(cost=best[f"{cost}_mean"].astype(float), acc=best[f"{ACC}_mean"].astype(float))
    return best, A.pareto_front(best, "cost", "acc", maximize_y=True)


def fig3_step_time():
    """Fig. 3: the supplementary run on ResNet/CIFAR-10 (the reference task), tuned test accuracy
    against the measured time of a training step (``results_supplementary/timing/timing.jsonl``:
    each configuration timed alone on one GPU, a cost that includes the optimizer's own arithmetic).
    It uses the package's selection (``analysis.select_best``, validation-selected, 95% Student-t
    CIs over seeds), Pareto front, colours and markers. ``plots.pareto`` takes any cost column, but
    it labels every configuration of the front, and with nine on the front the labels run into one
    another; the front is drawn here as a line with larger markers instead, and accuracy is printed
    in percent, as the text speaks of percentage points of accuracy. Full text width: two legend rows of seven
    and five entries (in the two-column layout the figure spans both columns)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    plots.setup_style(1.0)
    with plt.rc_context({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5}):
        supp = A.load(SUPPLEMENTARY)
        tim = pd.DataFrame([json.loads(l) for l in open(STEP_TIMES, encoding="utf-8") if l.strip()])
        key = ["model", "dataset", "optimizer", "sam"]
        supp = supp.merge(tim.assign(step_ms=1000 * tim["seconds_per_step"])[key + ["step_ms"]],
                          on=key, how="left")
        best, front = _cells(supp, "step_ms")
        assert len(best) == 35 and best["cost"].notna().all()
        on_front = set(zip(front["sam"], front["optimizer"]))

        fig = plt.figure(figsize=(LINEWIDTH_IN, 3.6))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.17])
        ax = fig.add_subplot(gs[0])
        lax = fig.add_subplot(gs[1])
        lax.axis("off")
        # Thirty-five seed CIs in two tight groups: the whiskers are thin, lightly coloured and
        # without caps, so that they do not hide the markers of their neighbours.
        for _, r in best.iterrows():
            on = (r["sam"], r["optimizer"]) in on_front
            c = plots.METHOD_COLOR.get(r["sam"], "0.4")
            ax.plot([r["cost"], r["cost"]], [100 * r["ci_lo"], 100 * r["ci_hi"]], color=c, lw=0.9,
                    alpha=0.55, zorder=1, solid_capstyle="butt")
            ax.plot([r["cost"]], [100 * r["acc"]], ls="", marker=plots.OPT_MARKER.get(r["optimizer"], "o"),
                    color=c, ms=7.0 if on else 5.4, mec="k", mew=1.0 if on else 0.5, zorder=4 if on else 3)
        f = front.sort_values("cost")
        ax.step(f["cost"], 100 * f["acc"], where="post", color="0.25", lw=1.0, zorder=2)
        ax.set_xlabel("measured time per training step (ms)")
        ax.set_ylabel("test accuracy (%)")
        ax.set_xlim(2.2, 11.0)
        assert best["cost"].min() > 2.2 and best["cost"].max() < 11.0
        pad = 4.0 * (best["ci_hi"].max() - best["ci_lo"].min())
        ax.set_ylim(100 * best["ci_lo"].min() - pad, 100 * best["ci_hi"].max() + pad)

        swatches = [plt.Line2D([], [], ls="", marker="s", ms=5.5, mec="k", mew=0.3,
                               color=plots.METHOD_COLOR[m], label=plots.disp(m)) for m in plots.METHOD_ORDER]
        marks = [plt.Line2D([], [], ls="", marker=plots.OPT_MARKER[o], color="0.35", mec="k", mew=0.3,
                            ms=5.5, label=plots.disp(o)) for o in plots.OPT_ORDER]
        first = lax.legend(handles=swatches, loc="upper center", bbox_to_anchor=(0.47, 1.0), ncol=7,
                           handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0)
        lax.add_artist(first)
        lax.legend(handles=marks, loc="lower center", bbox_to_anchor=(0.47, 0.0), ncol=5,
                   handletextpad=0.1, columnspacing=1.3, borderaxespad=0.0)
        return plots._save(fig, os.path.join(OUT, "vis_step_time_resnet_cifar10"))


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    plots.EXACT_SIZE = True           # written canvas == requested figsize == printed width
    plots.FORMATS = (".pdf", ".png")  # the manuscript includes the PDF; the PNG is its copy
    vis, lm = A.load(VISION), A.load(LANGUAGE)
    made = []

    # Fig. 2 -- language matrix, full text width (Fig. 1, the architecture diagram, is
    # figures/architecture.pdf, built from figures/architecture.tex).
    made.append(fig2_heatmap(lm))

    # The two vision rank panels are no longer printed: their mean ranks are already in the
    # manuscript's rank table, so at a 4000-word limit they cost a caption to add only a
    # picture of interval overlap. They are still drawn here because the repository's own
    # figure set references them; `hpsearch.py figures` writes the same panels into
    # results/figures. Their intervals are Table 3's: `plots.rank_summary`, `hpsearch.py
    # tables` and `paper/verify_claims.py` all compute them with `analysis.rank_table`.
    for by, name in (("optimizer", "vis_rank_optimizer"), ("sam", "vis_rank_sam")):
        made.append(plots.rank_summary(
            vis, out=os.path.join(OUT, name), by=by,
            figsize=(0.49 * LINEWIDTH_IN, 0.49 * LINEWIDTH_IN * 0.95)))

    # Fig. 3 -- accuracy against measured step time, supplementary run, full text width. (The
    # main study's accuracy-against-model-FLOPs plot, vis_pareto_resnet_cifar10, is no longer
    # printed, and nothing else in the repository uses it, so it is not drawn.)
    made.append(fig3_step_time())

    for p in made:
        print("  [fig]", os.path.relpath(p, ROOT) if p else "(skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
