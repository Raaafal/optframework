"""Publication-quality figures for the hyperparameter search.

Every panel that plots a point estimate carries a confidence interval; the exception is
:func:`headline_heatmap`, which prints per-cell values in a grid and has no room for one
(its seed spread is reported in the accompanying tables and in :func:`seed_strip`).

The figures are designed as a coherent story for a methods paper, in the order a reader meets
them:

* :func:`lr_sensitivity`        -- how each optimizer's accuracy depends on its learning rate
                                   (the basin width is the headline robustness signal).
* :func:`rho_sensitivity`       -- the classic SAM picture: accuracy vs. perturbation radius rho
                                   for every perturbation variant, against the ERM baseline.
* :func:`interaction_heatmap`   -- whether the best rho moves with the learning rate (on the
                                   shipped grid it does, so the axes are not separable; the
                                   figure bounds the error of tuning them one at a time).
* :func:`expected_performance`  -- the budget-fair comparison: expected best validation accuracy
                                   vs. number of search trials (Dodge et al. 2019; unbiased
                                   estimator of Tang et al. 2020).
* :func:`partial_dependence`    -- per-hyperparameter marginal sensitivity for the multi-knob
                                   methods, exposing which knobs actually matter.
* :func:`pareto`                -- accuracy vs. training compute, with the efficient frontier --
                                   the test a "for free" method has to pass.
* :func:`headline_heatmap`      -- the tuned optimizer x SAM accuracy matrix per model.
* :func:`rank_summary`          -- mean rank of each method across all model/dataset cells, with
                                   a bootstrap CI (a compact, aggregate verdict).
* :func:`sharpness_generalization` -- final sharpness vs. test accuracy, the mechanistic check.

Intervals over seeds are Student-*t* CIs (:func:`optframework.analysis.seed_ci`); bands over many
values (expected performance, binned sensitivity, mean ranks over groups) are bootstrap intervals.
Each figure is written as both ``.png`` (for quick viewing) and ``.pdf`` (vector, for the
manuscript); :data:`FORMATS` selects the files.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from . import analysis as A  # noqa: E402

# Okabe-Ito colour-blind-safe palette, assigned stably to methods and optimizers so a colour
# means the same thing in every figure.
_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
METHOD_ORDER = ["erm", "sam", "asam", "looksam", "msam", "saf", "mesa"]
OPT_ORDER = ["adamw", "sgd", "soap", "kl-soap", "kl-shampoo"]
MODEL_ORDER = ["mlp", "cnn", "resnet", "vit", "gpt2-test", "gpt2", "gpt2-medium", "gpt2-large"]
METHOD_COLOR = {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(METHOD_ORDER)}
OPT_COLOR = {o: _PALETTE[i % len(_PALETTE)] for i, o in enumerate(OPT_ORDER)}
# Marker per optimizer, so a figure can carry both axes at once (colour = SAM variant,
# marker = base optimizer) without a second panel.
OPT_MARKER = {"adamw": "o", "sgd": "s", "soap": "^", "kl-soap": "D", "kl-shampoo": "v"}

# Registry keys are lower-case command-line words; figures print the name the literature
# uses, so a label reads the same in a figure, a table and the running text.
DISPLAY = {
    "erm": "ERM", "sam": "SAM", "asam": "ASAM", "looksam": "LookSAM",
    "msam": "Momentum-SAM", "saf": "SAF", "mesa": "MESA",
    "adamw": "AdamW", "sgd": "SGD", "soap": "SOAP",
    "kl-soap": "KL-SOAP", "kl-shampoo": "KL-Shampoo",
    "mlp": "MLP", "cnn": "CNN", "resnet": "ResNet", "vit": "ViT",
    "gpt2-test": "GPT-2 (tiny)", "gpt2": "GPT-2 Small (124M)",
    "gpt2-medium": "GPT-2 Medium (355M)", "gpt2-large": "GPT-2 Large (774M)",
    "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "mnist": "MNIST",
    "fashionmnist": "Fashion-MNIST", "wikitext103": "WikiText-103", "synthetic": "synthetic",
}


def disp(name) -> str:
    """Publication spelling of a registry key (``kl-soap`` -> ``KL-SOAP``)."""
    return DISPLAY.get(str(name), str(name))


def _ctx_label(model=None, dataset=None) -> str:
    bits = [disp(x) for x in (model, dataset) if x]
    return "/".join(bits)


def _fit(ax, text, size, gutter=1.0):
    """Return a font size at which ``text`` fits the axes width.

    ``constrained_layout`` reserves height for a title or axis label but never narrows it, so on
    a figure drawn at a fixed print width an over-long one is clipped at the canvas edge. A
    proportional face averages roughly ``size/2`` points per character, i.e. ``144/size``
    characters per inch; ``gutter`` is the width the tick labels and y label take out of the
    figure before the axes begin."""
    avail = max(0.8, ax.figure.get_size_inches()[0] - gutter)
    while size > 5.5 and len(text) * (size / 144.0) > avail:
        size -= 0.25
    return size


def _fit_title(ax, text, gutter=1.0):
    ax.set_title(text, fontsize=_fit(ax, text, plt.rcParams["axes.titlesize"], gutter))


METRIC_LABEL = {
    "test_acc_at_best_val": "test accuracy (val-selected)",
    "best_val_acc": "best validation accuracy",
    "final_test_acc": "final test accuracy",
    "test_ppl_at_best_val": "test perplexity (val-selected)",
    "val_ppl_at_best_val": "validation perplexity",
    "final_test_ppl": "final test perplexity",
}


def setup_style(scale: float = 1.0):
    """A restrained, paper-ready Matplotlib style (no LaTeX dependency).

    ``scale`` multiplies every font size. A figure that a manuscript scales down to fit a
    column loses that factor again in print, so a figure meant to be included at, say, 80% of
    its natural width should be drawn with ``scale=1/0.8`` (or, better, drawn at the final
    width -- see the ``figsize`` arguments of the paper figures).
    """
    plt.rcParams.update({
        # TrueType (Type 42) outlines: journal PDF preflight flags the
        # matplotlib default Type 3 fonts.
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 130, "savefig.dpi": 220, "font.family": "serif",
        "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 11 * scale, "axes.titlesize": 12 * scale, "axes.labelsize": 11 * scale,
        "legend.fontsize": 9 * scale, "xtick.labelsize": 9 * scale,
        "ytick.labelsize": 9 * scale,
        "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.constrained_layout.use": True,
    })


def _fmt2(x: float) -> str:
    """Two decimals with true half-up rounding. ``f"{x:.2f}"`` rounds through
    the binary float, so an exact mean rank of 2.675 (= 107/40) prints as
    2.67 while the tables print 2.68; round in decimal instead."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(f"{x:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


# A tight bounding box crops to the drawn content, so the written file is *not* the requested
# ``figsize``. That is convenient for screen output and wrong for a manuscript, where the figure
# has to arrive at exactly the width it will be printed at. Set this to keep the canvas exact and
# let constrained_layout fit the labels inside it.
EXACT_SIZE = False

# The files each figure is written as (the manuscript keeps only the vector ``.pdf``).
FORMATS = (".png", ".pdf")


def _save(fig, out: str) -> str:
    """Write ``out`` in every format of :data:`FORMATS`; return the first path written."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bbox = None if EXACT_SIZE else "tight"
    for ext in FORMATS:
        fig.savefig(out + ext, bbox_inches=bbox)
    plt.close(fig)
    return out + FORMATS[0]


def _filter(df, **eq):
    m = np.ones(len(df), bool)
    for k, v in eq.items():
        if v is not None and k in df.columns:  # None means "do not constrain this axis"
            m &= (df[k] == v).to_numpy()
    return df[m]


def _robust_ylim(ax, values, lower_is_better, pad_frac=0.06):
    """Clamp the *worse* tail of a 1-D series to a Tukey fence and set it as the y-limit, so a
    diverged/collapsed series (sgd -> acc 0 or ppl ~1e3) cannot squash the informative band into a
    sliver. Off-scale points simply leave the view (their divergence is the point)."""
    yv = np.asarray(values, dtype=float)
    yv = yv[np.isfinite(yv)]
    if yv.size < 2:
        return
    q1, q3 = np.nanpercentile(yv, [25, 75])
    fence = 1.5 * (q3 - q1)
    if lower_is_better:
        ylo, yhi = float(yv.min()), float(min(yv.max(), q3 + fence))
    else:
        ylo, yhi = float(max(yv.min(), q1 - fence)), float(yv.max())
    pad = pad_frac * ((yhi - ylo) or 1.0)
    ax.set_ylim(ylo - pad, yhi + pad)


def _label(name, val):
    return f"{name}={val}"


# --------------------------------------------------------------------------------------------
# 1. Optimizer learning-rate sensitivity
# --------------------------------------------------------------------------------------------
def lr_sensitivity(df, out, model=None, dataset=None, metric="test_acc_at_best_val",
                   lower_is_better=False,
                   sam="erm"):
    """Accuracy vs. learning rate, one curve per optimizer, with a CI band over seeds."""
    setup_style()
    sub = _filter(df, sam=sam, model=model, dataset=dataset)
    agg = A.aggregate_seeds(sub, metric=metric)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    any_line = False
    for opt in OPT_ORDER:
        d = agg[agg["optimizer"] == opt].copy()
        if "optimizer.lr" not in d.columns or d["optimizer.lr"].nunique() < 2:
            continue
        d = d.sort_values("optimizer.lr")
        x = d["optimizer.lr"].to_numpy(float)
        ax.fill_between(x, d["ci_lo"], d["ci_hi"], color=OPT_COLOR[opt], alpha=0.18, lw=0)
        ax.plot(x, d["mean"], "-o", color=OPT_COLOR[opt], ms=4, label=disp(opt))
        if d["mean"].notna().any():
            best = d.loc[d["mean"].idxmin() if lower_is_better else d["mean"].idxmax()]
            ax.plot([best["optimizer.lr"]], [best["mean"]], "*", color=OPT_COLOR[opt], ms=14,
                    mec="k", mew=0.4, zorder=5)
        any_line = True
    if not any_line:
        plt.close(fig)
        return None
    _robust_ylim(ax, agg["mean"], lower_is_better)  # diverged sgd -> off-scale, keep the basin readable
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    ttl = "Optimizer learning-rate sensitivity"
    if model or dataset:
        ttl += f"  ({_ctx_label(model, dataset)})"
    ax.set_title(ttl)
    ax.legend(title="optimizer", ncol=2)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 2. SAM perturbation-radius (rho) sensitivity
# --------------------------------------------------------------------------------------------
def rho_sensitivity(df, out, optimizer="adamw", model=None, dataset=None,
                    metric="test_acc_at_best_val", lower_is_better=False,
                    variants=("sam", "asam", "looksam", "msam")):
    """Accuracy vs. rho for each perturbation variant, with the ERM baseline as a band."""
    setup_style()
    sub = _filter(df, optimizer=optimizer, model=model, dataset=dataset)
    agg = A.aggregate_seeds(sub, metric=metric)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    drawn = False
    for sam in variants:
        d = agg[agg["sam"] == sam].copy()
        if "sam.rho" not in d.columns or d["sam.rho"].nunique() < 2:
            continue
        d = d.sort_values("sam.rho")
        x = d["sam.rho"].to_numpy(float)
        ax.fill_between(x, d["ci_lo"], d["ci_hi"], color=METHOD_COLOR[sam], alpha=0.18, lw=0)
        ax.plot(x, d["mean"], "-o", color=METHOD_COLOR[sam], ms=4, label=disp(sam))
        if d["mean"].notna().any():
            best = d.loc[d["mean"].idxmin() if lower_is_better else d["mean"].idxmax()]
            ax.plot([best["sam.rho"]], [best["mean"]], "*", color=METHOD_COLOR[sam], ms=14,
                    mec="k", mew=0.4, zorder=5)
        drawn = True
    erm = agg[agg["sam"] == "erm"]
    if len(erm):
        e = erm.iloc[0]
        ax.axhspan(e["ci_lo"], e["ci_hi"], color="0.6", alpha=0.18, lw=0)
        ax.axhline(e["mean"], color="0.3", ls="--", lw=1.2, label="erm (no SAM)")
    if not drawn:
        plt.close(fig)
        return None
    _robust_ylim(ax, agg["mean"], lower_is_better)
    ax.set_xscale("log")
    ax.set_xlabel(r"perturbation radius $\rho$")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _ctx = _ctx_label(model, dataset)
    ax.set_title(rf"SAM $\rho$ sensitivity  (optimizer={disp(optimizer)}"
                 + (f", {_ctx}" if _ctx else "") + ")")
    ax.legend(title="sharpness method", ncol=2)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 3. Learning-rate x rho interaction heatmap
# --------------------------------------------------------------------------------------------
def interaction_heatmap(df, out, sam="sam", optimizer="adamw", model=None, dataset=None,
                        metric="test_acc_at_best_val", lower_is_better=False):
    """Mean accuracy over the (learning rate x rho) grid; the best cell is marked."""
    setup_style()
    sub = _filter(df, sam=sam, optimizer=optimizer, model=model, dataset=dataset)
    if not {"optimizer.lr", "sam.rho"} <= set(sub.columns):
        return None
    agg = A.aggregate_seeds(sub, metric=metric)
    if agg["optimizer.lr"].nunique() < 2 or agg["sam.rho"].nunique() < 2:
        return None
    piv = agg.pivot_table(index="sam.rho", columns="optimizer.lr", values="mean")
    piv = piv.sort_index(ascending=True).sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.pcolormesh(np.arange(piv.shape[1] + 1), np.arange(piv.shape[0] + 1),
                       piv.to_numpy(), cmap="viridis_r" if lower_is_better else "viridis",
                       shading="flat")
    ax.set_xticks(np.arange(piv.shape[1]) + 0.5)
    ax.set_xticklabels([f"{v:.1e}" for v in piv.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(piv.shape[0]) + 0.5)
    ax.set_yticklabels([f"{v:.1e}" for v in piv.index])
    ax.set_xlabel("learning rate")
    ax.set_ylabel(r"perturbation radius $\rho$")
    _mword = "perplexity" if "ppl" in metric else "accuracy"
    _ctx = _ctx_label(model, dataset)
    ax.set_title(f"{sam} + {optimizer}: {_mword} over (lr, $\\rho$)"
                 + (f"  ({_ctx})" if _ctx else ""))
    ax.grid(False)
    # Mark the best cell.
    arr = piv.to_numpy()
    bi, bj = np.unravel_index(np.nanargmin(arr) if lower_is_better else np.nanargmax(arr),
                              arr.shape)
    ax.plot(bj + 0.5, bi + 0.5, "*", color="white", ms=18, mec="k", mew=0.6)
    fig.colorbar(im, ax=ax, label=METRIC_LABEL.get(metric, metric))
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 4. Expected best performance vs. budget (Dodge et al. 2019; unbiased estimator, Tang et al. 2020)
# --------------------------------------------------------------------------------------------
def expected_performance(df, out, optimizer="adamw", model=None, dataset=None,
                         score_metric="best_val_acc", methods=None, max_budget=None, by="sam"):
    """Expected best-of-n validation accuracy vs. number of search trials, per method, with a
    bootstrap band -- the budget-fair method comparison. The curves use the unbiased estimator of
    :func:`analysis.expected_max_performance`, so they stop at each method's number of trials.

    ``by`` selects the comparison axis: ``"sam"`` draws one curve per SAM variant (the SAM
    search), ``"optimizer"`` one curve per optimizer (the optimizer search, where every row is
    sam=erm and pooling across optimizers would silently destroy the comparison)."""
    setup_style()
    sub = _filter(df, optimizer=optimizer, model=model, dataset=dataset)
    order = METHOD_ORDER if by == "sam" else OPT_ORDER
    palette = METHOD_COLOR if by == "sam" else OPT_COLOR
    names = methods or [m for m in order if m in set(sub[by])]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    drawn = False
    flat = []
    for name in names:
        cell = {by: name, "model": model, "dataset": dataset}
        if by == "sam":
            cell["optimizer"] = optimizer
        cell = {k: v for k, v in cell.items() if v is not None}
        scores = A.per_config_scores(sub, cell, score_metric=score_metric)
        scores = scores[np.isfinite(scores)]
        if scores.size == 0:
            continue
        if scores.size == 1:
            # One configuration (a method with nothing to tune, such as ERM): every budget buys
            # the same model, so its expected best is flat at that configuration's seed mean.
            # Its seeds are not trials -- treating them as such would let ERM "tune" its seed.
            flat.append((name, float(scores[0])))
            continue
        budgets = np.arange(1, (max_budget or scores.size) + 1)
        budgets = budgets[budgets <= scores.size]
        b, mean, lo, hi = A.expected_max_performance(scores, budgets=budgets)
        ax.fill_between(b, lo, hi, color=palette.get(name, "0.5"), alpha=0.15, lw=0)
        ax.plot(b, mean, "-", color=palette.get(name, "0.5"), label=f"{name} (K={scores.size})")
        drawn = True
    for name, v in flat:
        ax.axhline(v, color=palette.get(name, "0.5"), ls="--", lw=1.4,
                   label=f"{name} (one configuration)")
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    base = METRIC_LABEL.get(score_metric, score_metric).replace("best ", "")
    ax.set_xlabel("hyperparameter search budget (number of trials)")
    ax.set_ylabel(f"expected best {base}")
    ttl_ctx = f"optimizer={disp(optimizer)}" if by == "sam" else "per optimizer, ERM"
    ax.set_title(f"Expected validation performance vs. budget  ({ttl_ctx})")
    ax.legend(title="sharpness method" if by == "sam" else "optimizer", ncol=2)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 5. Per-hyperparameter marginal sensitivity (partial dependence)
# --------------------------------------------------------------------------------------------
def partial_dependence(df, out, target, name, optimizer="adamw", model=None, dataset=None,
                       metric="best_val_acc"):
    """One small panel per searched hyperparameter of a method, each a marginal sensitivity
    curve with a CI band -- shows which knobs the method is sensitive or robust to."""
    from .search import space_for

    setup_style()
    if target == "sam":
        sub = _filter(df, sam=name, optimizer=optimizer, model=model, dataset=dataset)
    else:
        sub = _filter(df, optimizer=name, model=model, dataset=dataset)
    space = space_for(target, name)
    cols = [(p, f"{target}.{p.name}") for p in space.dims if f"{target}.{p.name}" in sub.columns]
    cols = [(p, c) for p, c in cols if sub[c].nunique(dropna=False) > 1]
    if not cols:
        return None
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), squeeze=False)
    for ax, (p, col) in zip(axes[0], cols):
        centers, mean, lo, hi, counts = A.marginal_sensitivity(
            sub, col, metric=metric, log=(p.kind == "log"))
        ax.set_xlabel(p.name)
        ax.set_ylabel(METRIC_LABEL.get(metric, metric))
        if centers.size == 0:
            ax.text(0.5, 0.5, "no finite values", transform=ax.transAxes, ha="center",
                    va="center", color="0.4", style="italic")
            continue
        color = METHOD_COLOR.get(name, "#0072B2")
        if centers.dtype == object:
            # A categorical choice (e.g. betas pairs): one point per value, labelled by it.
            pos = np.arange(centers.size)
            ax.errorbar(pos, mean, yerr=[mean - lo, hi - mean], fmt="o", color=color, capsize=3,
                        ms=5)
            ax.set_xticks(pos)
            ax.set_xticklabels([_choice_label(c) for c in centers], rotation=20, ha="right")
            continue
        order = np.argsort(centers)
        centers, mean, lo, hi = centers[order], mean[order], lo[order], hi[order]
        ax.fill_between(centers, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(centers, mean, "-o", color=color, ms=4)
        if p.kind == "log":
            ax.set_xscale("log")
    fig.suptitle(f"{name.upper()} hyperparameter sensitivity"
                 f"{'  (opt=' + optimizer + ')' if target == 'sam' else ''}")
    return _save(fig, out)


def _choice_label(v) -> str:
    """A compact tick label for a categorical value: ``(0.9, 0.95)`` -> ``0.9/0.95``."""
    if isinstance(v, (tuple, list)):
        return "/".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in v)
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


# --------------------------------------------------------------------------------------------
# 6. Accuracy vs. compute (Pareto frontier)
# --------------------------------------------------------------------------------------------
def pareto(df, out, model=None, dataset=None, optimizer=None, metric="test_acc_at_best_val",
           cost="total_train_flops", lower_is_better=False, figsize=None, scale=1.0):
    """Tuned metric vs. training compute for each method, with the efficient frontier drawn.

    Each point is a method at its validation-selected configuration; bars are seed CIs. The cost
    axis is total training FLOPs (or forward+backward passes) as logged by the trainer. Colour
    encodes the sharpness method and marker shape the base optimizer, so the frontier can be read
    on both axes at once.
    """
    setup_style(scale)
    sub = _filter(df, model=model, dataset=dataset, optimizer=optimizer)
    if cost not in sub.columns or sub[cost].notna().sum() == 0:
        cost = "backward_passes"
    # The seed-mean cost of each cell's selected configuration (not of every configuration the
    # cell holds: a search index has many, at different costs).
    best = A.select_best(sub, report_metric=metric, extra_means=[cost])
    best = best.assign(cost=best[f"{cost}_mean"])
    # The two legends (colour = sharpness method, marker = base optimizer) live in a dedicated
    # axes below the plot rather than floating under it on ``bbox_to_anchor``. Anchored that way
    # they sit outside the axes, where neither ``constrained_layout`` nor a fixed canvas reserves
    # room for them, so the lower one was silently cropped whenever ``EXACT_SIZE`` pinned the
    # figure to its printed size -- the manuscript's Fig. 4 lost its marker key entirely. A
    # gridspec row is laid out like any other, so it cannot be cropped at any canvas size.
    fw, fh = figsize or (6.6, 4.6)
    n_meth = len({r["sam"] for _, r in best.iterrows()})
    leg_rows = -(-n_meth // 4) + 1 + 1 + 1          # method rows + its title + marker row + title
    leg_in = leg_rows * 0.185 * scale + 0.10        # ~one text line per row, plus padding
    fig = plt.figure(figsize=(fw, fh))
    gs = fig.add_gridspec(2, 1, height_ratios=[max(fh - leg_in, 0.6 * fh), leg_in])
    ax = fig.add_subplot(gs[0])
    lax = fig.add_subplot(gs[1])
    lax.axis("off")
    front = A.pareto_front(best.assign(**{metric: best[f"{metric}_mean"]}), "cost", metric,
                           maximize_y=not lower_is_better)
    front_keys = set(zip(front["sam"], front["optimizer"]))
    # Robust y-limits: diverged configs (e.g. sgd at gpt2-large, ppl ~ 4e2) otherwise stretch the
    # axis so the whole frontier collapses to an unreadable sliver with overlapping labels. Focus
    # the view on the informative band via a Tukey fence on the worse tail; configs outside it are
    # never on the frontier, so report them as an off-scale count instead of drawing them tiny.
    yv = best[f"{metric}_mean"].to_numpy(dtype=float)
    yv = yv[np.isfinite(yv)]
    q1, q3 = (np.nanpercentile(yv, [25, 75]) if yv.size else (0.0, 1.0))
    fence = 1.5 * (q3 - q1)
    if lower_is_better:
        in_fence = yv[yv <= q3 + fence]
        ylo, yhi = float(yv.min()), float(in_fence.max() if in_fence.size else yv.max())
    else:
        in_fence = yv[yv >= q1 - fence]
        ylo, yhi = float(in_fence.min() if in_fence.size else yv.min()), float(yv.max())
    # Every drawn point carries its seed CI, so limits taken from the means alone can clip a
    # whisker -- in the manuscript's ResNet/CIFAR-10 panel the frontier point's own upper bar ran
    # off the top uncapped. Widen to cover the intervals of the points that will be drawn.
    if {"ci_lo", "ci_hi"} <= set(best.columns):
        _m = best[f"{metric}_mean"].to_numpy(dtype=float)
        _in = np.isfinite(_m) & (_m >= ylo) & (_m <= yhi)
        for _col, _fn in (("ci_lo", min), ("ci_hi", max)):
            _c = best[_col].to_numpy(dtype=float)[_in]
            _c = _c[np.isfinite(_c)]
            if _c.size:
                if _col == "ci_lo":
                    ylo = _fn(ylo, float(_c.min()))
                else:
                    yhi = _fn(yhi, float(_c.max()))
    pad = 0.08 * ((yhi - ylo) or 1.0)
    ylo, yhi = ylo - pad, yhi + pad
    # Cost takes one value per sharpness method here, so many configurations land on the same
    # abscissa and hide one another: at ResNet/CIFAR-10, fifteen of the thirty-five points sit on
    # one of four cost levels. Dodging every point individually cannot fix that -- fifteen 6 pt
    # markers do not fit in the ~19 pt a cost level can safely borrow -- so dodge by *method*.
    # The optimizers of one method then share a sub-position and separate on the vertical axis,
    # which they do: their tuned accuracies differ by far more than the marker size. The band is
    # kept below half the smallest gap between neighbouring cost levels, so a dodged group never
    # drifts into its neighbour and the abscissa still reads as cost.
    _xs = best["cost"].to_numpy(dtype=float)
    _dodge = {}
    _fin = np.isfinite(_xs)
    _levels = np.unique(_xs[_fin])
    if _levels.size > 1:
        _band = 0.45 * float(np.min(np.diff(_levels)))
    else:                                     # no neighbour to collide with
        _band = 0.06 * (abs(float(_levels[0])) if _levels.size else 0.0)
    for _c in _levels:
        _idx = [i for i in range(len(_xs)) if _fin[i] and _xs[i] == _c]
        _meths = sorted({best.iloc[i]["sam"] for i in _idx})
        if len(_meths) > 1 and _band > 0:
            _step = _band / (len(_meths) - 1)
            for _i in _idx:
                _k = _meths.index(best.iloc[_i]["sam"])
                _dodge[best.index[_i]] = (_k - (len(_meths) - 1) / 2.0) * _step
    n_off, seen_sam, seen_opt = 0, set(), set()
    ann_fs = plt.rcParams["legend.fontsize"] * 0.85
    for _ix, r in best.iterrows():
        y = r[f"{metric}_mean"]
        if not (ylo <= y <= yhi):                 # diverged / off-scale: count, don't draw tiny
            n_off += 1
            continue
        c = METHOD_COLOR.get(r["sam"], "0.4")
        on_front = (r["sam"], r["optimizer"]) in front_keys
        lbl = disp(r["sam"]) if r["sam"] not in seen_sam else None
        seen_sam.add(r["sam"])
        seen_opt.add(r["optimizer"])
        x = r["cost"] + _dodge.get(_ix, 0.0)
        ax.errorbar(x, y,
                    yerr=[[max(0.0, y - r["ci_lo"])], [max(0.0, r["ci_hi"] - y)]],
                    fmt=OPT_MARKER.get(r["optimizer"], "o"), color=c,
                    ms=8 if on_front else 6, capsize=3, mec="k",
                    mew=1.0 if on_front else 0.6, label=lbl, zorder=3 if on_front else 2)
        if on_front:                              # label only the frontier configs (the story)
            ax.annotate(f"{disp(r['sam'])}/{disp(r['optimizer'])}", (x, y),
                        textcoords="offset points", xytext=(6, 4), fontsize=ann_fs)
    # Only draw the frontier when it has an extent. A single dominating configuration makes
    # ``ax.plot`` of one point draw nothing, which previously left a legend entry pointing at an
    # invisible line; say so in words instead.
    if len(front) > 1:
        ax.step(front["cost"], front[f"{metric}_mean"], where="post", color="0.3", lw=1.1,
                zorder=1)
    elif len(front) == 1:
        # Top-left, not bottom-left: when one configuration dominates it sits at the top of the
        # accuracy axis and everything else falls below, so the bottom corners are exactly where
        # the crowded low-accuracy points land and a note there washes them out.
        # Top *right*: a dominating configuration sits at the top left, and its own annotation
        # label reaches up and to the right of the marker, so a note in the left corner and that
        # label print as one block a line and a half apart.
        _corner_note(ax, 0.98, 0.98, "one configuration dominates (frontier is a single point)",
                     "right", ann_fs, va="top")
    ax.set_ylim(ylo, yhi)
    if n_off:
        _corner_note(ax, 0.99, 0.02, f"{n_off} config(s) off-scale (diverged)", "right", ann_fs)
    _cost_axis(ax, best["cost"], cost)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    ttl = ("Perplexity" if "ppl" in metric else "Accuracy") + " vs. compute"
    _ctx = _ctx_label(model, dataset)
    if _ctx:
        ttl += f" ({_ctx})"
    _fit_title(ax, ttl)
    # Two legends: colour = sharpness method (the series), marker = base optimizer. Both are
    # drawn in the dedicated ``lax`` row, stacked rather than side by side -- at one column
    # width they would otherwise overlap -- where they cannot cover the frontier they explain.
    _, lab = ax.get_legend_handles_labels()
    keys = [disp(m) for m in METHOD_ORDER if disp(m) in lab]
    lfs = plt.rcParams["legend.fontsize"] * 0.9
    # Draw the colour key on a neutral square rather than reusing the errorbar handles. Those
    # handles carry whichever optimizer marker happened to be plotted first, so every sharpness
    # entry came out as a triangle -- directly above a marker key saying that a triangle means
    # SOAP. One glyph, two contradictory meanings, twenty points apart.
    swatches = [plt.Line2D([], [], ls="", marker="s", ms=6.5, mec="k", mew=0.3,
                           color=METHOD_COLOR.get(m, "0.4"), label=disp(m))
                for m in METHOD_ORDER if disp(m) in lab]
    leg = lax.legend(swatches, keys, loc="upper center",
                     bbox_to_anchor=(0.5, 1.06), ncol=4, title="sharpness method",
                     fontsize=lfs, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0)
    leg.get_title().set_fontsize(lfs)
    marks = [plt.Line2D([], [], ls="", marker=OPT_MARKER.get(o, "o"), color="0.35", mec="k",
                        mew=0.3, ms=6, label=disp(o))
             for o in OPT_ORDER if o in seen_opt]
    if marks:
        leg2 = lax.legend(handles=marks, loc="lower center", bbox_to_anchor=(0.5, -0.06),
                          ncol=5, title="base optimizer", fontsize=lfs, handletextpad=0.3,
                          columnspacing=1.0, borderaxespad=0.0)
        leg2.get_title().set_fontsize(lfs)
        lax.add_artist(leg)
    return _save(fig, out)


def _corner_note(ax, x, y, text, ha, fontsize, va="bottom"):
    """An in-axes annotation that stays readable wherever the data happen to fall.

    These notes sit in a corner in axes coordinates, so a data point can land on top of one: in
    the manuscript's ResNet/CIFAR-10 panel a LookSAM marker covered the ``f`` of ``frontier``.
    An opaque-enough backing patch and a high ``zorder`` keep the text legible without hiding
    the point, which stays visible around it."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
            color="0.4", style="italic", zorder=6,
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.5))


def _cost_axis(ax, values, cost):
    """Label and scale the compute axis.

    FLOP counts are large numbers whose interesting spread is often under one decade; a log axis
    then produces overlapping ``2.2 x 10^14``-style ticks. Within a decade, plot linearly and move
    the power of ten into the axis label instead."""
    import matplotlib.ticker as mticker
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    # "model training FLOPs", not "total": the trainer counts the model's own forward and
    # backward work, so an optimizer's internal arithmetic (a preconditioner's eigendecomposition,
    # say) is not in this number. Calling it "total" contradicts the caption that says so.
    name = "model training FLOPs" if cost == "total_train_flops" else cost.replace("_", " ")
    if v.size and v.max() / v.min() < 10:
        e = int(np.floor(np.log10(v.max())))
        # :g drops the trailing zero, so a tick at 2.0 printed a bare "2" between "1.8" and
        # "2.2". Fix the decimals instead.
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x / 10 ** e:.1f}"))
        ax.set_xlabel(f"{name} ($\\times 10^{{{e}}}$)")
    else:
        ax.set_xscale("log")
        ax.set_xlabel(name)


def _ink_on(rgba):
    """Return "white" or "black", whichever reads better on ``rgba``.

    Uses the WCAG relative-luminance contrast ratio rather than a cut on perceived brightness:
    on a mid-range viridis cell the two agree on neither the winner nor the margin, and white
    text there lands near 2.5:1, well under the 4.5:1 readability floor."""
    def _lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * _lin(rgba[0]) + 0.7152 * _lin(rgba[1]) + 0.0722 * _lin(rgba[2])
    return "white" if (1.05 / (lum + 0.05)) >= ((lum + 0.05) / 0.05) else "black"


# --------------------------------------------------------------------------------------------
# 7. Tuned optimizer x SAM accuracy matrix
# --------------------------------------------------------------------------------------------
def headline_heatmap(df, out, dataset=None, metric="test_acc_at_best_val",
                     lower_is_better=False, as_percent=True, layout="row",
                     figsize=None, scale=1.0):
    """One heatmap per model of the tuned (SAM x optimizer) metric, val-selected per cell.

    Colour is normalised *within each model panel* (model scales differ enough -- e.g. gpt2 ~18
    ppl vs gpt2-large ~13 ppl -- that a single shared scale washes out the within-panel SAM x
    optimizer structure the figure exists to show); each panel carries its own colourbar. Diverged
    cells are clamped to a Tukey fence (true value still printed in-cell, colourbar grows an
    'extend' arrow), and the best cell of each panel is boxed in red. ``as_percent`` renders
    accuracies in %; for perplexity pass ``as_percent=False, lower_is_better=True`` (colour map
    reversed so the best cell is always brightest).

    ``layout="column"`` stacks the model panels vertically instead of side by side. Side by side
    is compact on screen, but in a one-column manuscript three panels of five optimizers share
    the text width, and the in-cell numbers shrink below legibility; stacking gives every panel
    the full width."""
    import matplotlib.ticker as mticker
    from matplotlib.patches import Rectangle
    setup_style(scale)
    sub = _filter(df, dataset=dataset)
    models = [m for m in MODEL_ORDER if m in set(sub["model"])]
    if not models:
        return None
    best = A.select_best(sub, report_metric=metric)
    stacked = layout == "column"
    if figsize is None:
        figsize = (5.0, 2.6 * len(models)) if stacked else (4.2 * len(models), 4.0)
    fig, axes = plt.subplots(len(models) if stacked else 1, 1 if stacked else len(models),
                             figsize=figsize, squeeze=False)
    panels = [axes[i][0] for i in range(len(models))] if stacked else list(axes[0])
    sams = [s for s in METHOD_ORDER if s in set(best["sam"])]
    opts = [o for o in OPT_ORDER if o in set(best["optimizer"])]
    cmap = "viridis_r" if lower_is_better else "viridis"
    value_fs = plt.rcParams["ytick.labelsize"] * (1.0 if stacked else 0.83)
    scale = 100.0 if as_percent else 1.0
    # Enough decimals that the boxed best cell is distinguishable from its runners-up. Tuned
    # perplexities separate in the second decimal (the 774M panel's best cell wins by 0.046%),
    # so one decimal printed three cells as an identical "13.0" and made the red box
    # unverifiable from the figure.
    prec = 1 if as_percent else 2
    for ax, model in zip(panels, models):
        M = np.full((len(sams), len(opts)), np.nan)
        bm = best[best["model"] == model]
        for _, r in bm.iterrows():
            if r["sam"] in sams and r["optimizer"] in opts:
                M[sams.index(r["sam"]), opts.index(r["optimizer"])] = r[f"{metric}_mean"]
        # Per-panel robust colour limits: clamp the *worse* tail (a diverged optimizer column)
        # to a Tukey fence so the contested band keeps full colour resolution within this model.
        v = M[np.isfinite(M)]
        if v.size:
            q1, q3 = np.nanpercentile(v, [25, 75])
            fence = 1.5 * (q3 - q1)
            # Clamp to the most extreme value that is still *inside* the fence, not to the fence
            # itself: the gap between them carries no data, and spending colour range on it
            # flattens the contested band the panel exists to resolve.
            if lower_is_better:
                inside = v[v <= q3 + fence]
                vmin = float(v.min())
                vmax = float(inside.max() if inside.size else v.max())
                extend = "max" if v.max() > vmax else "neither"
            else:
                inside = v[v >= q1 - fence]
                vmin = float(inside.min() if inside.size else v.min())
                vmax = float(v.max())
                extend = "min" if v.min() < vmin else "neither"
            if vmax <= vmin:
                vmin, vmax = float(v.min()), float(v.max()) or 1.0
        else:
            vmin = vmax = None
            extend = "neither"
        # pcolormesh (not imshow) keeps the panel true vector: imshow embeds a raster image,
        # which a journal preflight reports as mixed-mode art.
        edges_x = np.arange(len(opts) + 1) - 0.5
        edges_y = np.arange(len(sams) + 1) - 0.5
        im = ax.pcolormesh(edges_x, edges_y, np.ma.masked_invalid(M), cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="flat", linewidth=0, rasterized=False)
        ax.set_xlim(edges_x[0], edges_x[-1])
        ax.set_ylim(edges_y[-1], edges_y[0])   # row 0 on top, as in the tables
        last = ax is panels[-1]
        ax.set_xticks(range(len(opts)))
        # Stacked panels share one optimizer axis: label it once, under the bottom panel.
        ax.set_xticklabels([disp(o) for o in opts] if (last or not stacked) else [],
                           rotation=20 if stacked else 45, ha="right",
                           rotation_mode="anchor")
        ax.set_yticks(range(len(sams)))
        ax.set_yticklabels([disp(s) for s in sams] if (stacked or ax is panels[0]) else [])
        # Which axis is which is only stated in the non-stacked title ("sharpness method x
        # optimizer"), so the stacked layout the manuscript uses shipped with two unnamed
        # axes. Name them on the panels that carry tick labels.
        if last or not stacked:
            ax.set_xlabel("optimizer")
        if ax is panels[len(panels) // 2] if stacked else ax is panels[0]:
            ax.set_ylabel("sharpness method")
        # Stacked, the figure carries a suptitle over the panels, and that suptitle is set at
        # 0.92 of the title size -- so panel titles left at full size outranked the heading they
        # sit under. Set them below it.
        ax.set_title(disp(model),
                     fontsize=plt.rcParams["axes.titlesize"] * (0.85 if stacked else 1.0))
        ax.grid(False)
        if v.size:  # box the best (lowest ppl / highest acc) cell of this panel
            bi, bj = np.unravel_index(
                np.nanargmin(M) if lower_is_better else np.nanargmax(M), M.shape)
            # clip_on=False: the stroke is centred on the cell boundary, so for a best cell in the
            # outer row or column the axes clip path cut the outer half away and the box printed
            # at half weight on two of its four sides -- on the figure's key annotation.
            ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec="red", lw=1.8,
                                   zorder=5, clip_on=False))
        for i in range(len(sams)):
            for j in range(len(opts)):
                if np.isfinite(M[i, j]):
                    # Contrast from the rendered cell's own colour. A numeric midpoint puts two
                    # cells that print the same rounded value on opposite sides of the threshold,
                    # which reads as an error. Pick whichever of white/black has the higher WCAG
                    # contrast ratio: a 0.5 cut on perceived brightness leaves white text on
                    # mid-range viridis at roughly 2.5:1, below the 4.5:1 readability floor.
                    # A diverged cell in the hundreds does not need the two decimals that
                    # separate the tuned cells; printing "1200.79" beside "14.16" only
                    # implies a precision the run does not have.
                    val = scale * M[i, j]
                    txt = f"{val:.0f}" if abs(val) >= 100 else f"{val:.{prec}f}"
                    ax.text(j, i, txt, ha="center", va="center",
                            color=_ink_on(im.cmap(im.norm(M[i, j]))), fontsize=value_fs)
        # The metric is named once in the suptitle, so repeating it beside every panel's
        # colourbar wastes the width the panels need -- but three unlabelled bars on three
        # different scales name no unit at all. Label the middle one only.
        cb = fig.colorbar(im, ax=ax, shrink=0.85, extend=extend, pad=0.02,
                          label=(METRIC_LABEL.get(metric, metric)
                                 if (not stacked or ax is panels[len(panels) // 2]) else None))
        if cb.solids is not None:      # matplotlib rasterizes colourbar solids by default
            cb.solids.set_rasterized(False)
        cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"] * 0.9)
        if not stacked:
            cb.ax.yaxis.label.set_size(plt.rcParams["axes.labelsize"] * 0.85)
        if as_percent:
            cb.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        elif vmax is not None and abs(vmax) < 100:
            # One decimal on every bar. Left to the default locator each panel picks its own
            # precision from its own range, so the three bars of one figure disagreed -- the
            # 124M panel printing 18.2/18.4/18.6 beside the 774M panel printing 13/14/15, whose
            # lowest tick also sat above that panel's own printed minimum of 12.96.
            cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    metric_title = "perplexity" if "ppl" in metric else "accuracy"
    better = "lower is better" if lower_is_better else "higher is better"
    ns = sorted({int(x) for x in best["n_seeds"]}) if "n_seeds" in best.columns else []
    nstr = ("" if not ns else f"; n = {ns[0]} seeds/cell" if len(ns) == 1
            else f"; n = {ns[0]}–{ns[-1]} seeds/cell")   # en dash: it is a numeric range
    # The dataset is folded into the phrase when stacked, and only then. The side-by-side title
    # carries a "sharpness method × optimizer" clause that separates the two parentheticals;
    # the stacked one does not, so appending "(dataset)" after "(lower is better)" printed a
    # double parenthetical -- "Tuned test perplexity (lower is better) (WikiText-103)".
    if stacked:
        ttl = f"Tuned test {metric_title}" + (f" on {disp(dataset)}" if dataset else "")
        ttl += f" ({better})"
    else:
        ttl = (f"Tuned {metric_title} ({better}): sharpness method × optimizer"
               + (f" ({disp(dataset)})" if dataset else ""))
    fig.suptitle(ttl,
                 fontsize=plt.rcParams["axes.titlesize"] * (0.92 if stacked else 1.0))
    # supxlabel, not a free-floating fig.text: constrained_layout reserves space for it, so the
    # note cannot land on top of the bottom panel's tick labels.
    fig.supxlabel(f"color normalized within each model panel; red box = best cell{nstr}",
                  fontsize=plt.rcParams["legend.fontsize"] * 0.9, color="0.4")
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 8. Mean rank of each method across cells (aggregate verdict)
# --------------------------------------------------------------------------------------------
def rank_summary(df, out, metric="test_acc_at_best_val", by="sam", optimizer=None,
                 n_boot=5000, seed=0, lower_is_better=False, figsize=None, scale=1.0):
    """Mean rank (1 = best) of each method across all model/dataset cells, with a bootstrap CI.

    Ranking within each cell controls for the wildly different difficulty of cells, so the
    aggregate is not dominated by the easiest dataset -- a more honest cross-task verdict than
    averaging raw accuracies (Demsar 2006).
    """
    setup_style(scale)
    sub = _filter(df, optimizer=optimizer)
    best = A.select_best(sub, report_metric=metric)
    cell_cols = [c for c in ["model", "dataset"] + (["optimizer"] if by == "sam" else ["sam"])
                 if c in best.columns and best[c].nunique() > 0]
    # Ranked only within *complete* groups (every compared method present), with the same
    # bootstrap as the rankings table and the manuscript's rank table (analysis.rank_table), so
    # the intervals drawn here are the ones printed there.
    table = A.rank_table(best, by, cell_cols, metric, lower_is_better, n_boot=n_boot, seed=seed)
    if not table:
        return None
    ranks = {name: v for name, v in table.items()}
    import matplotlib.ticker as mticker
    items = sorted(ranks.items(), key=lambda kv: kv[1][0])
    labels = [k for k, _ in items]
    # Fixed height (not per-label) so panels with different label counts align
    # when placed side by side in a paper figure.
    fig, ax = plt.subplots(figsize=(figsize or (6.2, 5.2)))
    hi_max = 0.0
    for i, (name, (mean_rank, lo, hi, _n)) in enumerate(items):
        hi_max = max(hi_max, float(hi))
        # One neutral fill for every bar. The y labels already name the method, and a
        # per-method colour would clash across the two panels of a side-by-side figure (the
        # sharpness and optimizer palettes are independent, so one colour would stand for two
        # different methods under a single caption).
        # Bars start at rank 1, not 0: rank 1 is the best attainable value, so the length that
        # carries meaning is the excess over it. Starting at 0 both implies an unreachable
        # value and leaves a quarter of the axis as dead space, which stretches the bars of the
        # two side-by-side panels by different amounts and breaks their comparability.
        ax.barh(i, mean_rank - 1.0, left=1.0, color="0.72", edgecolor="0.30", linewidth=0.6)
        ax.plot([lo, hi], [i, i], color="k", lw=1.2, marker="|", ms=4)
        ax.text(hi, i, f"  {_fmt2(mean_rank)}", va="center", ha="left",
                fontsize=plt.rcParams["ytick.labelsize"])
    # Span the whole achievable rank range (1..n), so two panels ranking different numbers of
    # methods stay length-comparable side by side; widen if a printed value would be clipped.
    ax.set_xlim(1.0, max(len(labels), 1.0 + (hi_max - 1.0) * 1.16))
    # Ranks are whole numbers, so ticks at 2.5 / 5.0 / 7.5 label positions no rank can take.
    # Integer ticks also keep the two panels of a side-by-side figure typographically alike.
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([disp(k) for k in labels])
    ax.invert_yaxis()
    n_cells = sorted({v[3] for v in ranks.values()})
    label_n = str(n_cells[0]) if len(n_cells) == 1 else f"{n_cells[0]}-{n_cells[-1]}"
    _mword = "perplexity" if "ppl" in metric else "accuracy"
    # The cell count lives in the caption; at one-column width the axis label has no room for it.
    xlab = (f"mean {_mword} rank (1 = best)" if figsize else
            f"mean {_mword} rank, {label_n} cells (1 = best)")
    # The axes are inset by the longest y tick label on the left and the printed mean on the
    # right; both come out of the width an axis label or title can use.
    gutter = 0.5 + max(len(disp(k)) for k in labels) * plt.rcParams["ytick.labelsize"] / 144.0
    ax.set_xlabel(xlab, fontsize=_fit(ax, xlab, plt.rcParams["axes.labelsize"] * 0.9, gutter))
    _fit_title(ax, "Sharpness methods" if by == "sam" else "Optimizers", gutter)
    return _save(fig, out)


# --------------------------------------------------------------------------------------------
# 9. Sharpness vs. generalization (mechanistic check; needs the sharpness probes)
# --------------------------------------------------------------------------------------------
def seed_strip(df, out, model=None, dataset=None, optimizer="adamw",
               metric="test_acc_at_best_val", lower_is_better=False):
    """Per-seed strip plot for one (model, dataset, optimizer) cell: every seed's value as a jittered
    dot, with the mean (solid bar) and median (dashed) overlaid. Exposes outlier seeds the headline
    mean/CI hide -- e.g. the gpt2-large/adamw ERM seed (~15.3 vs the ~14.4 cluster) that inflates
    erm's mean and manufactures an apparent SAM edge. Where mean and median diverge, the cell is
    outlier-driven."""
    setup_style()
    sub = _filter(df, model=model, dataset=dataset, optimizer=optimizer)
    if sub.empty or metric not in sub.columns:
        return None
    sams = [s for s in METHOD_ORDER if s in set(sub["sam"])]
    if not sams:
        return None
    fig, ax = plt.subplots(figsize=(1.05 * len(sams) + 1.6, 4.0))
    rng = np.random.default_rng(0)
    for i, sam in enumerate(sams):
        vals = sub[sub["sam"] == sam][metric].astype(float).to_numpy()
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        x = i + (rng.random(vals.size) - 0.5) * 0.16
        c = METHOD_COLOR.get(sam, "0.4")
        ax.scatter(x, vals, s=34, color=c, edgecolor="k", linewidth=0.4, zorder=3)
        m, med = float(np.mean(vals)), float(np.median(vals))
        ax.plot([i - 0.30, i + 0.30], [m, m], color="k", lw=2.0, zorder=4)
        ax.plot([i - 0.24, i + 0.24], [med, med], color="0.45", lw=1.4, ls="--", zorder=4)
    ax.set_xticks(range(len(sams)))
    ax.set_xticklabels([disp(s) for s in sams])
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    better = "lower is better" if lower_is_better else "higher is better"
    ctx = _ctx_label(model, dataset)
    ax.set_title(f"Per-seed spread  ({ctx}, optimizer={disp(optimizer)}; {better})")
    ax.text(0.99, 0.02, "solid = mean,  dashed = median", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="0.4")
    return _save(fig, out)


def sharpness_generalization(df, out, model=None, dataset=None, metric="test_acc_at_best_val",
                             sharp="final_hessian_lambda_max", lower_is_better=None):
    """Final sharpness vs. test accuracy per method, CIs over the method's runs as error bars.

    Tests the premise behind every SAM method -- that flatter minima (lower sharpness) generalize
    better. Only populated when a search is run with the sharpness/Hessian probes enabled.
    ``lower_is_better`` defaults to true for a perplexity metric.
    """
    setup_style()
    if lower_is_better is None:
        lower_is_better = "ppl" in metric
    sub = _filter(df, model=model, dataset=dataset)
    if sharp not in sub.columns or sub[sharp].notna().sum() == 0:
        return None
    # Exclude diverged runs: a failed optimizer (e.g. sgd at gpt2-large, ppl ~ 4e2) otherwise
    # dominates each method's pooled mean and inflates the CI to meaninglessness, hiding the
    # sharpness<->generalization relationship this figure exists to show. A run is dropped only
    # when its reported metric lies beyond the Tukey fence on the *worse* side (below it for
    # accuracy, above it for perplexity): a fence on both sides would also drop the best runs,
    # which on ResNet/CIFAR-10 meant most of SOAP's. The figure says how many it dropped.
    sub, n_dropped = _drop_diverged(sub, metric, lower_is_better)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for sam in [m for m in METHOD_ORDER if m in set(sub["sam"])]:
        d = sub[sub["sam"] == sam]
        xs = d[sharp].astype(float).to_numpy()
        ys = d[metric].astype(float).to_numpy()
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() == 0:
            continue
        xm, xl, xh = A.seed_ci(xs[ok])
        ym, yl, yh = A.seed_ci(ys[ok])
        ax.errorbar(xm, ym, xerr=[[xm - xl], [xh - xm]], yerr=[[ym - yl], [yh - ym]],
                    fmt="o", ms=7, color=METHOD_COLOR.get(sam, "0.4"), capsize=3,
                    label=disp(sam),
                    mec="k", mew=0.3)
    ax.set_xlabel("final sharpness: " + sharp.replace("final_", "").replace("_", " ")
                  + "  (lower = flatter)")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    _ctx = _ctx_label(model, dataset)
    ax.set_title("Sharpness vs. generalization" + (f"  ({_ctx}, all optimizers)" if _ctx else ""))
    ax.legend(title="sharpness method", ncol=2)
    _corner_note(ax, 0.99, 0.02,
                 f"{n_dropped} diverged run(s) beyond the Tukey fence left out" if n_dropped
                 else "no run left out", "right", plt.rcParams["legend.fontsize"] * 0.85)
    return _save(fig, out)


def _drop_diverged(sub, metric, lower_is_better):
    """``(rows kept, number dropped)``: rows whose ``metric`` lies beyond the Tukey fence
    (1.5 IQR) on the worse side -- below it for a higher-is-better metric, above it for a
    lower-is-better one. Non-finite values (diverged runs) are dropped too."""
    mv = sub[metric].astype(float).to_numpy()
    finite = mv[np.isfinite(mv)]
    if not finite.size:
        return sub, 0
    q1, q3 = np.nanpercentile(finite, [25, 75])
    f = 1.5 * (q3 - q1)
    keep = np.isfinite(mv) & ((mv <= q3 + f) if lower_is_better else (mv >= q1 - f))
    return sub[keep], int(len(sub) - keep.sum())


def _selected_epochs(sel, arr):
    """Each run's epoch of best validation accuracy (1-based), over the runs with a finite pick
    and a finite metric there. ``sel`` holds the runs' validation-accuracy curves and ``arr`` the
    plotted metric's curves, one row per run. A run takes its first best validation accuracy, as
    the trainer selects, so its metric at that epoch is its reported ``*_at_best_val``. The
    epochs stay whole: runs that select different epochs have no common epoch, and their mean
    (3.67 from 4, 3 and 4) is not one."""
    epochs = []
    for s, r in zip(np.asarray(sel, float), np.asarray(arr, float)):
        if np.isfinite(s).any():
            e = int(np.nanargmax(s))
            if np.isfinite(r[e]):
                epochs.append(e + 1)
    return np.array(epochs, dtype=int)


# Size of a star picked by every run of a method; a star picked by a share p of the runs has
# p times its area.
_STAR_MS = 13.0

# Notes for zero-width bands, by model. At 124M the bfloat16 evaluation step (about 0.2%) is
# coarser than the seed spread, so all seeds of a method can log the same perplexity and the
# band collapses (study_limitations.md section 2.8). Only the 124M figure carries the note.
_ZERO_BAND_NOTE = {
    "gpt2": "zero-width band: all seeds logged the same\n"
            "bfloat16-rounded perplexity (step \u22480.2%\n"
            "at 124M; study_limitations.md \u00a72.8)",
}


# --------------------------------------------------------------------------------------------
# 10. Generalization dynamics: the metric vs. training progress (when does a method's gain appear?)
# --------------------------------------------------------------------------------------------
def generalization_dynamics(df, out, model=None, dataset=None, optimizer=None,
                            metric="test_ppl", methods=None, lower_is_better=True):
    """The reported metric vs. training epoch for each method (mean with a Student-*t* CI over
    seeds), read from the per-epoch curve files (``<run_id>.jsonl``) next to the index.

    The direct test of *when* a sharpness-aware method's generalization benefit appears: in an
    overfitting regime ERM's curve bottoms out and rises again while a method that closes the
    train-test gap stays lower for longer. Uses the same runs the headline summarises (the full
    per-epoch curve is always logged) -- no extra runs needed.

    Stars mark the epochs the protocol selects -- each run's own epoch of best validation
    accuracy -- on the seed-mean curve, at whole epochs only, sized by the share of runs that
    select the epoch.
    """
    import json as _json

    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    setup_style()
    sub = _filter(df, model=model, dataset=dataset, optimizer=optimizer)
    if sub.empty or "__source__" not in sub.columns or "run_id" not in sub.columns:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    drawn = False
    n_ep, split, zero_band = 0, False, False
    for sam in (methods or [m for m in METHOD_ORDER if m in set(sub["sam"])]):
        curves, sel_curves = [], []
        for _, r in sub[sub["sam"] == sam].iterrows():
            path = os.path.join(os.path.dirname(str(r["__source__"])), f"{r['run_id']}.jsonl")
            if not os.path.exists(path):
                continue
            vals, sels = [], []
            with open(path) as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        rec = _json.loads(ln)
                    except Exception:
                        continue
                    if metric in rec:
                        vals.append(float(rec[metric]))
                        sels.append(float(rec.get("val_acc", "nan")))
            if vals:
                curves.append(vals)
                sel_curves.append(sels)
        if not curves:
            continue
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves], dtype=float)  # (seeds, epochs)
        sel = np.array([c[:n] for c in sel_curves], dtype=float)
        ep = np.arange(1, n + 1)
        # nan-aware throughout: a diverged seed (NaN ppl from some epoch on) must not blank the
        # mean curve, the CI band, or the marker for the surviving seeds.
        mean = np.nanmean(arr, 0)
        ci = np.array([A.seed_ci(arr[:, j]) for j in range(n)])
        lo, hi = ci[:, 1], ci[:, 2]
        # A band of zero width over two or more seeds: they all logged the same value.
        zero_band = zero_band or bool(np.any((np.isfinite(arr).sum(0) >= 2) & (hi - lo == 0)))
        col = METHOD_COLOR.get(sam, "0.4")
        ax.fill_between(ep, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(ep, mean, "-o", color=col, ms=4, label=disp(sam))
        n_ep = max(n_ep, n)
        # Star the epochs the protocol selects: each run's own epoch of best validation accuracy
        # (its first, as the trainer selects), never the test curve's optimum, and never the
        # seed-mean curve's best epoch, which runs need not select. A star sits on the curve at
        # a whole epoch; runs that disagree give one smaller star per epoch they select, not one
        # star at their mean epoch, which is no epoch and lies on no curve.
        epochs = _selected_epochs(sel, arr)
        if epochs.size:
            picks, counts = np.unique(epochs, return_counts=True)
            split = split or len(picks) > 1
            for e, k in zip(picks, counts):
                ax.plot([e], [mean[e - 1]], "*", color=col, ms=_STAR_MS * np.sqrt(k / epochs.size),
                        mec="k", mew=0.4, zorder=5)
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xticks(range(1, n_ep + 1))
    ax.set_xlabel("training epoch")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric.replace("_", " ")))
    ttl = "Generalization dynamics"
    if model or dataset:
        ttl += f"  ({_ctx_label(model, dataset)})"
    if optimizer:
        ttl += f"  [{disp(optimizer)}]"
    ax.set_title(ttl)
    # The key says what a star is: the epoch of best validation accuracy, the protocol's
    # selection rule -- not the best epoch of the plotted (test) metric.
    handles, names = ax.get_legend_handles_labels()
    key = dict(ls="none", marker="*", color="0.6", mec="k", mew=0.4)
    if split:
        handles.append((Line2D([], [], ms=_STAR_MS, **key),
                        Line2D([], [], ms=_STAR_MS * np.sqrt(1 / 3), **key)))
        names.append("epoch of best validation accuracy\n(star size: share of runs)")
    else:
        handles.append(Line2D([], [], ms=_STAR_MS, **key))
        names.append("epoch of best validation accuracy\n(all runs)")
    ax.legend(handles, names, title="sharpness method", ncol=2,
              handler_map={tuple: HandlerTuple(ndivide=None)})
    note = _ZERO_BAND_NOTE.get(model) if zero_band and "ppl" in metric else None
    if note:
        _corner_note(ax, 0.01, 0.02, note, "left", plt.rcParams["legend.fontsize"] * 0.85)
    return _save(fig, out)
