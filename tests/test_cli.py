"""Tests for the CLI: one command launching a method/optimizer across many models."""
import json
import os

from optframework.cli import build_configs, parse_args, main


def test_parse_and_build_grid():
    args = parse_args([
        "--sam", "mesa", "--optimizer", "kl-soap",
        "--models", "mlp,cnn", "--datasets", "synthetic", "--seeds", "0,1",
        "--epochs", "1",
    ])
    configs = build_configs(args)
    assert len(configs) == 4  # 2 models x 1 dataset x 2 seeds
    assert all(c.sam == "mesa" and c.optimizer == "kl-soap" for c in configs)
    assert {c.model for c in configs} == {"mlp", "cnn"}
    assert {c.seed for c in configs} == {0, 1}


def test_models_alias_singular():
    args = parse_args(["--model", "vit", "--dataset", "mnist"])
    configs = build_configs(args)
    assert len(configs) == 1
    assert configs[0].model == "vit"
    assert configs[0].dataset == "mnist"


def test_opt_and_sam_hparam_parsing():
    args = parse_args([
        "--sam", "sam", "--opt-hparam", "lr=0.01", "--opt-hparam", "weight_decay=0.05",
        "--sam-hparam", "rho=0.2", "--sam-hparam", "adaptive=true",
    ])
    cfg = build_configs(args)[0]
    assert cfg.optimizer_hparams["lr"] == 0.01
    assert isinstance(cfg.optimizer_hparams["lr"], float)
    assert cfg.optimizer_hparams["weight_decay"] == 0.05
    assert cfg.sam_hparams["rho"] == 0.2
    assert cfg.sam_hparams["adaptive"] is True


def test_convenience_lr_and_rho_flags():
    args = parse_args(["--lr", "0.02", "--rho", "0.3", "--weight-decay", "0.001"])
    cfg = build_configs(args)[0]
    assert cfg.optimizer_hparams["lr"] == 0.02
    assert cfg.optimizer_hparams["weight_decay"] == 0.001
    assert cfg.sam_hparams["rho"] == 0.3


def test_default_single_config():
    cfg = build_configs(parse_args([]))[0]
    assert cfg.sam == "erm"
    assert cfg.optimizer == "adamw"


def test_main_runs_grid_end_to_end(tmp_path):
    rc = main([
        "--sam", "sam", "--optimizer", "adamw",
        "--models", "mlp", "--datasets", "synthetic", "--seeds", "0",
        "--epochs", "1", "--device", "cpu", "--workers", "1",
        "--batch-size", "32", "--num-workers", "0",
        "--out-dir", str(tmp_path), "--data-root", str(tmp_path),
    ])
    assert rc == 0
    index = os.path.join(str(tmp_path), "index.jsonl")
    assert os.path.exists(index)
    rows = [json.loads(l) for l in open(index) if l.strip()]
    assert len(rows) == 1
    assert rows[0]["sam"] == "sam" and rows[0]["optimizer"] == "adamw"


def test_main_concurrent_two_models(tmp_path):
    rc = main([
        "--sam", "erm", "--optimizer", "adamw",
        "--models", "mlp,cnn", "--datasets", "synthetic", "--seeds", "0",
        "--epochs", "1", "--device", "cpu", "--workers", "2",
        "--batch-size", "32", "--num-workers", "0",
        "--out-dir", str(tmp_path), "--data-root", str(tmp_path),
    ])
    assert rc == 0
    rows = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl")) if l.strip()]
    assert {r["model"] for r in rows} == {"mlp", "cnn"}


def test_main_serial_multi_config_isolates_and_completes(tmp_path):
    """A multi-run sweep with workers=1 must still run every config (each in its own subprocess)
    and log them all -- not silently stop after the first."""
    rc = main([
        "--sam", "erm", "--optimizer", "adamw",
        "--models", "mlp,cnn", "--datasets", "synthetic", "--seeds", "0",
        "--epochs", "1", "--device", "cpu", "--workers", "1",
        "--batch-size", "32", "--num-workers", "0",
        "--out-dir", str(tmp_path), "--data-root", str(tmp_path),
    ])
    assert rc == 0
    rows = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl")) if l.strip()]
    assert {r["model"] for r in rows} == {"mlp", "cnn"}


def test_sweep_writes_relative_out_dir_to_caller_cwd(tmp_path, monkeypatch):
    """A multi-run sweep with a *relative* --out-dir must write under the caller's working
    directory -- exactly where an in-process single run would -- not under the package directory.
    Regression guard: the per-run subprocess must inherit the caller's cwd."""
    monkeypatch.chdir(tmp_path)
    rc = main([
        "--sam", "erm", "--optimizer", "adamw",
        "--models", "mlp,cnn", "--datasets", "synthetic", "--seeds", "0",
        "--epochs", "1", "--device", "cpu", "--workers", "1",
        "--batch-size", "32", "--num-workers", "0",
        "--out-dir", "./sweep_out",
    ])
    assert rc == 0
    index = tmp_path / "sweep_out" / "index.jsonl"
    assert index.exists()  # resolved against the caller cwd, not the package root
    rows = [json.loads(l) for l in open(index) if l.strip()]
    assert {r["model"] for r in rows} == {"mlp", "cnn"}


def test_val_fraction_and_sharpness_flags():
    cfg = build_configs(parse_args(
        ["--val-fraction", "0.2", "--log-sharpness", "--hessian-sharpness"]))[0]
    assert cfg.val_fraction == 0.2
    assert cfg.log_sharpness is True
    assert cfg.hessian_sharpness is True
    # both probes are opt-in: off by default
    d = build_configs(parse_args([]))[0]
    assert d.val_fraction == 0.1 and d.log_sharpness is False and d.hessian_sharpness is False


def test_list_valued_hparam_parses_to_list():
    cfg = build_configs(parse_args(["--opt-hparam", "betas=0.9,0.999"]))[0]
    assert cfg.optimizer_hparams["betas"] == [0.9, 0.999]


def test_run_id_robust_to_list_hparam():
    # the config must still produce a filename-safe run_id with a list-valued hparam
    cfg = build_configs(parse_args(["--opt-hparam", "betas=0.9,0.999"]))[0]
    rid = cfg.run_id()
    assert not any(c in rid for c in '/\\:*?"<>|')
