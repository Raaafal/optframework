"""Resume and de-duplication: completed runs are recognised by experiment identity, repeated
commands add no rows, and the analysis counts a run recorded twice once."""
import json
import os

import pytest

from optframework import analysis as A
from optframework.cli import main as cli_main
from optframework.config import ExperimentConfig
from optframework.search import CompletedRuns, _unique_experiments, run_configs
from optframework.train import _append_line_atomically, run_experiment


def _cfg(out_dir, **kw):
    base = dict(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0, epochs=1,
                batch_size=64, device="cpu", num_workers=0, augment=False, out_dir=str(out_dir),
                data_root=str(out_dir), optimizer_hparams={"lr": 0.05, "weight_decay": 0.0})
    base.update(kw)
    return ExperimentConfig(**base)


def _rows(d):
    with open(os.path.join(str(d), "index.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_completed_run_is_recognised_under_another_run_id(tmp_path):
    run_experiment(_cfg(tmp_path))
    same = _cfg(str(tmp_path) + os.sep, download=False, num_workers=3, data_root="/elsewhere",
                optimizer_hparams={"lr": 0.05000000000000001, "weight_decay": 0.0})
    assert same.run_id() != _cfg(tmp_path).run_id()
    assert same in CompletedRuns([same])
    for other in (_cfg(tmp_path, seed=1), _cfg(tmp_path, epochs=2),
                  _cfg(tmp_path, optimizer_hparams={"lr": 0.06, "weight_decay": 0.0})):
        assert other not in CompletedRuns([other])


def test_run_ids_attributes_a_run_recorded_under_another_run_id(tmp_path):
    run_experiment(_cfg(tmp_path))
    rid = _rows(tmp_path)[0]["run_id"]
    same = _cfg(str(tmp_path) + os.sep, num_workers=3)     # another run id, the same experiment
    other = _cfg(tmp_path, seed=1)
    assert same.run_id() != rid
    assert CompletedRuns([same, other]).run_ids([same, other]) == {rid}
    assert CompletedRuns([other]).run_ids([other]) == set()


def test_record_without_its_json_is_matched_by_run_id_only(tmp_path):
    cfg = _cfg(tmp_path)
    run_experiment(cfg)
    os.remove(os.path.join(str(tmp_path), cfg.run_id() + ".json"))
    assert cfg in CompletedRuns([cfg])
    assert _cfg(tmp_path, download=False) not in CompletedRuns([cfg])


def test_unique_experiments_keeps_one_config_per_experiment(tmp_path):
    a, b = _cfg(tmp_path), _cfg(tmp_path, num_workers=4)
    c = _cfg(tmp_path / "other")              # another out_dir: another study's run
    assert _unique_experiments([a, b, c]) == [a, c]


def test_run_configs_skips_completed_and_repeated_runs(tmp_path, capsys):
    run_experiment(_cfg(tmp_path))
    assert run_configs([_cfg(tmp_path, num_workers=1), _cfg(tmp_path, num_workers=2)],
                       workers=1) == []
    assert len(_rows(tmp_path)) == 1
    assert "already complete" in capsys.readouterr().out


def test_repeating_a_run_py_command_adds_no_row(tmp_path):
    argv = ["--sam", "erm", "--model", "mlp", "--dataset", "synthetic", "--epochs", "1",
            "--device", "cpu", "--num-workers", "0", "--no-augment", "--out-dir", str(tmp_path),
            "--data-root", str(tmp_path)]
    assert cli_main(argv) == 0
    assert cli_main(argv) == 0                         # resumes: nothing to do
    assert len(_rows(tmp_path)) == 1
    assert cli_main(argv + ["--rerun"]) == 0           # explicit re-run appends
    assert len(_rows(tmp_path)) == 2


def test_append_after_a_torn_line_keeps_the_new_row_whole(tmp_path):
    p = os.path.join(str(tmp_path), "index.jsonl")
    with open(p, "w") as f:
        f.write(json.dumps({"run_id": "a", "seed": 0}) + "\n")
        f.write('{"run_id": "b", "se')                 # a writer killed mid-line
    _append_line_atomically(p, json.dumps({"run_id": "c", "seed": 2}) + "\n")
    with open(p) as f:
        lines = f.read().splitlines()
    assert lines[-1] == json.dumps({"run_id": "c", "seed": 2})
    df = A.load(p)                                     # one torn line costs one row
    assert sorted(df["run_id"]) == ["a", "c"]


def test_append_to_a_healthy_file_adds_no_blank_line(tmp_path):
    p = os.path.join(str(tmp_path), "index.jsonl")
    _append_line_atomically(p, "1\n")
    _append_line_atomically(p, "2\n")
    with open(p) as f:
        assert f.read() == "1\n2\n"


def _write_index(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(**kw):
    r = {"run_id": "r", "sam": "sam", "optimizer": "adamw", "model": "cnn", "dataset": "cifar10",
         "seed": 0, "epochs": 5, "sam.rho": 0.05, "optimizer.lr": 0.001,
         "best_val_acc": 0.5, "test_acc_at_best_val": 0.5}
    r.update(kw)
    return r


def test_load_counts_a_run_recorded_twice_once(tmp_path, capsys):
    p = os.path.join(str(tmp_path), "index.jsonl")
    _write_index(p, [_row(run_id="a", seed=0, test_acc_at_best_val=0.50),
                     _row(run_id="a", seed=0, test_acc_at_best_val=0.50),   # same run id
                     _row(run_id="b", seed=0, test_acc_at_best_val=0.52),   # same config + seed
                     _row(run_id="c", seed=1, test_acc_at_best_val=0.60),
                     _row(run_id="d", seed=1, epochs=6, test_acc_at_best_val=0.70)])
    df = A.load(p)
    assert sorted(df["run_id"]) == ["a", "c", "d"]
    assert "dropped 2 row(s)" in capsys.readouterr().out
    assert len(A.load(p, dedupe=False)) == 5


def test_rows_predating_a_protocol_column_join_their_configuration(tmp_path):
    """An old row (no max_train_blocks) and a new row (with it) of the same run are one run."""
    p = os.path.join(str(tmp_path), "index.jsonl")
    _write_index(p, [_row(run_id="old", seed=0), _row(run_id="new", seed=0, max_train_blocks=64),
                     _row(run_id="new1", seed=1, max_train_blocks=64)])
    df = A.load(p)
    assert sorted(df["run_id"]) == ["new1", "old"]


def test_float_noise_does_not_split_a_configuration(tmp_path):
    p = os.path.join(str(tmp_path), "index.jsonl")
    _write_index(p, [_row(run_id="a", seed=0, **{"optimizer.betas": [0.9, 0.9500000000000001]}),
                     _row(run_id="b", seed=1, **{"optimizer.betas": [0.9, 0.95]}),
                     _row(run_id="c", seed=2, **{"optimizer.betas": [0.9, 0.95]}),
                     _row(run_id="d", seed=0, sam="asam", **{"optimizer.betas": [0.9, 0.99]})])
    df = A.load(p)
    sam = df[df["sam"] == "sam"]
    assert set(sam["optimizer.betas"]) == {(0.9, 0.95)}      # the most frequent value
    best = A.select_best(df)
    assert int(best[best["sam"] == "sam"]["n_seeds"].iloc[0]) == 3


def test_load_parses_floats_exactly(tmp_path):
    p = os.path.join(str(tmp_path), "index.jsonl")
    _write_index(p, [_row(**{"optimizer.weight_decay": 0.00013857758113277067})])
    assert A.load(p)["optimizer.weight_decay"].iloc[0] == 0.00013857758113277067


def test_legacy_saf_rows_get_the_effective_kl_start(tmp_path):
    p = os.path.join(str(tmp_path), "index.jsonl")
    _write_index(p, [_row(run_id="a", sam="saf", **{"sam.lookback": 3, "sam.kl_start_epoch": 1}),
                     _row(run_id="b", sam="saf", seed=1,
                          **{"sam.lookback": 1, "sam.kl_start_epoch": 2})])
    df = A.load(p).sort_values("run_id")
    assert df["sam.kl_start_epoch"].tolist() == [3, 2]


def test_index_row_records_effective_values_and_code_version(tmp_path):
    cfg = _cfg(tmp_path, sam="saf", epochs=2,
               sam_hparams={"lookback": 2, "kl_start_epoch": 1, "reinforce": 0.1})
    res = run_experiment(cfg)
    row = _rows(tmp_path)[0]
    assert row["sam.kl_start_epoch"] == 2                   # SAF's effective start, not the request
    assert res["config"]["sam_hparams"]["kl_start_epoch"] == 1   # the request stays in the config
    cv = res["metadata"]["code_version"]
    assert len(cv["source_sha256"]) == 64
    assert row["code_version"]


def test_param_groups_record_the_configured_learning_rate(tmp_path):
    """The schedule decays the lr in place; the record keeps the configured value."""
    res = run_experiment(_cfg(tmp_path, epochs=3, min_lr=0.0))
    groups = res["metadata"]["effective_optimizer_param_groups"]
    assert groups[0]["lr"] == pytest.approx(0.05)
    assert res["history"][-1]["lr"] < 0.05
