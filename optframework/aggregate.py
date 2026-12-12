"""Aggregate an ``index.jsonl`` over seeds into a publication-ready mean ± std table.

From the shell::

    python -m optframework.aggregate results/index.jsonl [metric]

As a library::

    from optframework.aggregate import aggregate
    table = aggregate("results/index.jsonl", metric="test_acc_at_best_val")

Each output row aggregates the runs that are identical in everything but the seed, so the
mean / std / sem are exactly the per-configuration statistics you report in a results table.
"""
from __future__ import annotations

DEFAULT_GROUP_KEYS = ("sam", "optimizer", "model", "dataset")


def load_index(path):
    """Load an ``index.jsonl`` (one run per line) into a DataFrame."""
    import pandas as pd

    # Pass a file handle (not the path string) so pandas never treats the argument as literal JSON.
    with open(path) as f:
        return pd.read_json(f, lines=True)


def aggregate(index, metric="test_acc_at_best_val", group_keys=DEFAULT_GROUP_KEYS):
    """Mean / std / sem / count of ``metric`` over seeds, grouped by ``group_keys``.

    ``index`` may be a path to an ``index.jsonl`` or an already-loaded DataFrame. Only group keys
    actually present in the data are used. Returns a DataFrame (one row per configuration) sorted
    by mean descending; ``std``/``sem`` are ``NaN`` for single-seed configurations.
    """
    df = index if hasattr(index, "groupby") else load_index(index)
    if metric not in df.columns:
        raise KeyError(f"metric '{metric}' not in index columns: {sorted(df.columns)}")
    keys = [k for k in group_keys if k in df.columns]
    out = df.groupby(keys)[metric].agg(["mean", "std", "count"]).reset_index()
    out["sem"] = out["std"] / out["count"] ** 0.5
    return out.sort_values("mean", ascending=False).reset_index(drop=True)


def _main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: python -m optframework.aggregate <index.jsonl> [metric]")
        return 1
    metric = argv[1] if len(argv) > 1 else "test_acc_at_best_val"
    table = aggregate(argv[0], metric=metric)

    import pandas as pd

    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
