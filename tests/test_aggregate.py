"""Tests for the seed-aggregation helper that turns index.jsonl into a mean +/- std table."""
import json

import pytest

from optframework.aggregate import aggregate


def _write_index(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _grid(metric_by_sam):
    rows = []
    for sam, base in metric_by_sam.items():
        for seed in (0, 1, 2):
            rows.append({"sam": sam, "optimizer": "adamw", "model": "cnn", "dataset": "cifar10",
                         "seed": seed, "test_acc_at_best_val": base + 0.01 * seed})
    return rows


def test_aggregate_mean_std_count_over_seeds(tmp_path):
    p = tmp_path / "index.jsonl"
    _write_index(p, _grid({"erm": 0.80, "sam": 0.85}))
    t = aggregate(str(p), metric="test_acc_at_best_val")
    assert list(t["count"]) == [3, 3]
    sam_row = t[t["sam"] == "sam"].iloc[0]
    assert abs(sam_row["mean"] - 0.86) < 1e-9          # (0.85 + 0.86 + 0.87) / 3
    assert abs(sam_row["std"] - 0.01) < 1e-9
    assert t.iloc[0]["sam"] == "sam"                   # sorted by mean, descending


def test_aggregate_accepts_dataframe_input(tmp_path):
    import pandas as pd

    p = tmp_path / "index.jsonl"
    _write_index(p, _grid({"erm": 0.5}))
    df = pd.read_json(str(p), lines=True)
    out = aggregate(df, metric="test_acc_at_best_val")
    assert len(out) == 1 and out.iloc[0]["count"] == 3


def test_aggregate_unknown_metric_raises(tmp_path):
    p = tmp_path / "index.jsonl"
    _write_index(p, _grid({"erm": 0.5}))
    with pytest.raises(KeyError):
        aggregate(str(p), metric="not_a_column")
