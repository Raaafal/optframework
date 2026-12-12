"""Aggregate an ``index.jsonl`` over seeds into a publication-ready table.

From the shell::

    python -m optframework.aggregate results/headline/index.jsonl
    python -m optframework.aggregate results_llm_h100/headline/index.jsonl test_ppl_at_best_val

As a library::

    from optframework.aggregate import aggregate
    table = aggregate("results/headline/index.jsonl", metric="test_acc_at_best_val")

Each output row aggregates the runs that are identical in everything but the seed -- the same
cell (SAM variant, optimizer, model, dataset), the same hyperparameters and the same protocol
settings -- so the mean / std / sem and the 95% CI are the per-configuration statistics you
report in a results table. Rows are read with :func:`optframework.analysis.load`, which skips a
torn line and counts a run recorded twice once.
"""
from __future__ import annotations

DEFAULT_GROUP_KEYS = ("sam", "optimizer", "model", "dataset")


def load_index(path):
    """Load an ``index.jsonl`` (one run per line) into a DataFrame (:func:`analysis.load`)."""
    from .analysis import load

    return load(path)


def lower_is_better(metric: str) -> bool:
    """Whether smaller values of ``metric`` are better (perplexities and losses)."""
    return "ppl" in metric or "loss" in metric


def aggregate(index, metric="test_acc_at_best_val", group_keys=DEFAULT_GROUP_KEYS,
              ascending=None, ci=None):
    """Mean / std / sem / count and a 95% CI of ``metric`` over seeds, per configuration.

    ``index`` may be a path to an ``index.jsonl`` or an already-loaded DataFrame. A configuration
    is the group keys present in the data plus every varying hyperparameter and protocol column,
    so different hyperparameter settings of one cell are separate rows, never pooled as seeds.
    The CI is Student-*t* (``ci="bootstrap"`` for the percentile bootstrap); ``count`` is the
    number of finite (non-diverged) seeds behind the statistics. Rows are sorted best first:
    ascending for a lower-is-better metric (perplexity, loss), descending otherwise, unless
    ``ascending`` says otherwise; ``std``/``sem`` are ``NaN`` for single-seed configurations.
    """
    from .analysis import aggregate_seeds

    df = index if hasattr(index, "groupby") else load_index(index)
    if metric not in df.columns:
        raise KeyError(f"metric '{metric}' not in index columns: {sorted(df.columns)}")
    out = aggregate_seeds(df, metric=metric, group_keys=group_keys, ci=ci)
    out.loc[out["count"] < 2, "sem"] = float("nan")
    if ascending is None:
        ascending = lower_is_better(metric)
    cols = [c for c in out.columns if c not in ("mean", "std", "sem", "ci_lo", "ci_hi", "count")]
    out = out[cols + ["mean", "std", "sem", "ci_lo", "ci_hi", "count"]]
    return out.sort_values("mean", ascending=ascending, kind="mergesort",
                           na_position="last").reset_index(drop=True)


def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m optframework.aggregate",
        description="Aggregate an index.jsonl over seeds: one row per configuration with the "
                    "mean, std, sem, a 95%% CI and the seed count, best first.")
    p.add_argument("index", help="path to an index.jsonl")
    p.add_argument("metric", nargs="?", default="test_acc_at_best_val",
                   help="column to aggregate (default: %(default)s)")
    order = p.add_mutually_exclusive_group()
    order.add_argument("--ascending", dest="ascending", action="store_true", default=None,
                       help="sort smallest first (default for perplexity and loss metrics)")
    order.add_argument("--descending", dest="ascending", action="store_false",
                       help="sort largest first (default for every other metric)")
    p.add_argument("--ci", choices=("t", "bootstrap"), default="t",
                   help="interval over seeds (default: %(default)s)")
    args = p.parse_args(argv)
    table = aggregate(args.index, metric=args.metric, ascending=args.ascending, ci=args.ci)

    import pandas as pd

    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
