"""End-to-end Trainer tests on the offline synthetic dataset, plus logging guarantees."""
import json
import math
import os

import pytest

from optframework.config import ExperimentConfig
from optframework.train import Trainer, run_experiment


def _cfg(out_dir, **kw):
    base = dict(
        sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0,
        epochs=4, batch_size=32, device="cpu", num_workers=0, augment=False,
        out_dir=str(out_dir), data_root=str(out_dir),
        optimizer_hparams={"lr": 0.05, "weight_decay": 0.0},
    )
    base.update(kw)
    return ExperimentConfig(**base)


def test_run_experiment_returns_results(tmp_path):
    results = run_experiment(_cfg(tmp_path))
    for key in ["config", "metadata", "history", "summary"]:
        assert key in results
    assert len(results["history"]) == 4


def test_history_rows_have_metrics(tmp_path):
    results = run_experiment(_cfg(tmp_path))
    row = results["history"][0]
    for key in ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"]:
        assert key in row


def test_metadata_records_param_count_and_versions(tmp_path):
    results = run_experiment(_cfg(tmp_path))
    md = results["metadata"]
    assert md["num_parameters"] > 0
    assert md["num_parameters"] <= 11650
    assert "torch_version" in md and "timestamp" in md


def test_training_improves(tmp_path):
    results = run_experiment(_cfg(tmp_path, epochs=6))
    hist = results["history"]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert results["summary"]["best_val_acc"] > 0.4


def test_results_json_written_and_named(tmp_path):
    cfg = _cfg(tmp_path, sam="mesa", optimizer="adamw", model="mlp", seed=3)
    run_experiment(cfg)
    fname = cfg.run_id() + ".json"
    path = os.path.join(str(tmp_path), fname)
    assert os.path.exists(path)
    assert "sam=mesa" in fname and "opt=adamw" in fname and "seed=3" in fname


@pytest.mark.requires_kl
def test_results_json_config_is_extractable(tmp_path):
    cfg = _cfg(tmp_path, sam="msam", optimizer="kl-soap")
    run_experiment(cfg)
    with open(os.path.join(str(tmp_path), cfg.run_id() + ".json")) as f:
        data = json.load(f)
    assert data["config"]["sam"] == "msam"
    assert data["config"]["optimizer"] == "kl-soap"
    # flat block makes every setting trivially greppable
    assert data["config_flat"]["sam"] == "msam"
    assert data["config_flat"]["optimizer"] == "kl-soap"


def test_summary_and_index_record_base_lr(tmp_path):
    """The effective starting LR must always be a first-class field in summary and the index --
    including when it comes from an optimizer default (no --lr), which is otherwise only
    recoverable from per-epoch history."""
    # 1) Explicit LR is recorded verbatim.
    cfg = _cfg(tmp_path, optimizer_hparams={"lr": 0.017, "weight_decay": 0.0})
    res = run_experiment(cfg)
    assert res["summary"]["base_lr"] == 0.017
    row = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl")) if l.strip()][-1]
    assert row["base_lr"] == 0.017  # summary fields flow into the index row

    # 2) A default LR (no lr in optimizer_hparams) is still captured -- SOAP's builder default 3e-3.
    cfg2 = _cfg(tmp_path / "d2", optimizer="soap", optimizer_hparams={})
    res2 = run_experiment(cfg2)
    assert res2["summary"]["base_lr"] == 3e-3


def test_history_logs_train_val_test_and_timing(tmp_path):
    row = run_experiment(_cfg(tmp_path))["history"][0]
    for key in ["train_loss", "train_acc", "val_loss", "val_acc", "test_loss", "test_acc",
                "train_seconds", "samples_per_sec", "seconds"]:
        assert key in row
    assert row["samples_per_sec"] > 0
    assert row["train_seconds"] <= row["seconds"] + 1e-6  # training time excludes the eval passes


def test_summary_records_test_metric_and_training_time(tmp_path):
    s = run_experiment(_cfg(tmp_path))["summary"]
    for key in ["best_val_acc", "best_epoch", "test_acc_at_best_val",
                "final_test_acc", "total_train_seconds", "total_seconds"]:
        assert key in s
    assert s["total_train_seconds"] <= s["total_seconds"] + 1e-6


def test_sharpness_logged_when_enabled_and_omitted_when_disabled(tmp_path):
    on = run_experiment(_cfg(tmp_path / "on", log_sharpness=True))
    assert "grad_norm" in on["history"][0] and "sharpness" in on["history"][0]
    assert "final_sharpness" in on["summary"] and "final_grad_norm" in on["summary"]
    off = run_experiment(_cfg(tmp_path / "off", log_sharpness=False))
    assert "sharpness" not in off["history"][0] and "grad_norm" not in off["history"][0]
    assert "final_sharpness" not in off["summary"]


def test_sharpness_probe_is_rng_neutral(tmp_path):
    """Toggling sharpness logging must not change the trained model at all -- the probe takes its
    batch without consuming the training RNG and restores the perturbed weights bit-for-bit."""
    a = run_experiment(_cfg(tmp_path / "a", seed=0, epochs=3, augment=True, log_sharpness=True))
    b = run_experiment(_cfg(tmp_path / "b", seed=0, epochs=3, augment=True, log_sharpness=False))
    assert [r["train_loss"] for r in a["history"]] == [r["train_loss"] for r in b["history"]]


def test_hessian_eig_and_trace_on_known_diagonal():
    """loss = 0.5 wᵀ diag(d) w has Hessian diag(d): lambda_max = max(d), trace = sum(d). The
    Hutchinson trace is exact for a diagonal Hessian under Rademacher probes."""
    import torch
    from optframework.train import hessian_eig_and_trace

    d = torch.tensor([1.0, 3.0, 9.0, 2.0, 0.5])
    w = torch.nn.Parameter(torch.randn(5))
    lam, tr = hessian_eig_and_trace(lambda: 0.5 * (d * w * w).sum(), [w],
                                    power_iters=60, hutchinson_samples=8)
    assert abs(lam - 9.0) < 1e-3
    assert abs(tr - float(d.sum())) < 1e-4


def test_hessian_lambda_max_matches_dense_eigvalsh():
    """Power iteration must recover the dominant (largest-magnitude) eigenvalue of a dense
    symmetric Hessian (loss = 0.5 wᵀ A w => Hessian = A)."""
    import torch
    from optframework.train import hessian_eig_and_trace

    eigs = torch.tensor([10.0, 3.0, 1.0, -1.0, -2.0, 0.5])
    Q, _ = torch.linalg.qr(torch.randn(6, 6))
    A = Q @ torch.diag(eigs) @ Q.T
    w = torch.nn.Parameter(torch.randn(6))
    lam, _ = hessian_eig_and_trace(lambda: 0.5 * (w @ (A @ w)), [w], power_iters=100)
    assert abs(lam - 10.0) < 1e-2  # dominant eigenvalue, signed Rayleigh quotient


def test_hessian_probe_supports_vit_attention(tmp_path):
    """Regression: Hessian-vector products must work through attention. The flash/mem-efficient
    SDPA kernels have no second derivative, so the probe must force the math kernel -- otherwise a
    `vit` run with --hessian-sharpness crashes."""
    import math

    res = run_experiment(_cfg(tmp_path, model="vit", hessian_sharpness=True, epochs=2))
    assert math.isfinite(res["history"][0]["hessian_lambda_max"])
    assert math.isfinite(res["history"][-1]["hessian_trace"])


def test_hessian_probe_supports_batchnorm_model(tmp_path):
    """Regression: Hessian-vector products must work through BatchNorm in eval mode. The conv
    models (cnn/resnet) take a different double-backward path than the BN-free mlp/vit, so a
    `--hessian-sharpness` run on them must still yield finite curvature (not a NaN or a crash)."""
    import math

    res = run_experiment(_cfg(tmp_path, model="cnn", hessian_sharpness=True, epochs=2))
    assert math.isfinite(res["history"][0]["hessian_lambda_max"])
    assert math.isfinite(res["history"][-1]["hessian_trace"])


def test_hessian_logged_when_enabled_and_off_by_default(tmp_path):
    import math

    on = run_experiment(_cfg(tmp_path / "on", hessian_sharpness=True))
    h = on["history"][0]
    assert math.isfinite(h["hessian_lambda_max"]) and math.isfinite(h["hessian_trace"])
    assert "final_hessian_lambda_max" in on["summary"]
    off = run_experiment(_cfg(tmp_path / "off"))  # default: both sharpness probes off
    assert "hessian_lambda_max" not in off["history"][0]
    assert "sharpness" not in off["history"][0]


def test_hessian_probe_is_rng_neutral(tmp_path):
    """Enabling the Hessian probe must not change the trained model (random probe vectors are
    drawn under a saved/restored RNG; no optimizer step is taken)."""
    a = run_experiment(_cfg(tmp_path / "a", seed=0, epochs=3, augment=True, hessian_sharpness=True))
    b = run_experiment(_cfg(tmp_path / "b", seed=0, epochs=3, augment=True, hessian_sharpness=False))
    assert [r["train_loss"] for r in a["history"]] == [r["train_loss"] for r in b["history"]]


def test_compute_accounting_logged(tmp_path):
    """Forward/backward pass counts, per-step cost factors and total training FLOPs are recorded."""
    res = run_experiment(_cfg(tmp_path, sam="sam", epochs=2))
    s = res["summary"]
    assert s["forward_passes_per_step"] == 2.0 and s["backward_passes_per_step"] == 2.0  # SAM = 2x
    assert s["forward_passes"] > 0
    md = res["metadata"]
    try:  # FlopCounterMode exists from torch 2.1 on; where it does, FLOPs must be measured
        from torch.utils.flop_counter import FlopCounterMode  # noqa: F401
    except ImportError:
        pytest.skip("this torch build has no FlopCounterMode")
    assert md["flops_per_sample_forward"] is not None and md["flops_per_sample_forward"] > 0
    assert md["flops_per_sample_forward_backward"] > md["flops_per_sample_forward"]
    assert s["total_train_flops"] > 0


def test_metadata_records_effective_hparams_sizes_and_version(tmp_path):
    # SOAP with no explicit lr: its builder defaults (lr 3e-3, precondition_frequency) are captured.
    md = run_experiment(_cfg(tmp_path, optimizer="soap", optimizer_hparams={}))["metadata"]
    eff = md["effective_optimizer_hparams"]
    assert eff["lr"] == 3e-3 and "precondition_frequency" in eff
    assert md["effective_sam_hparams"] == {}  # erm has no hyperparameters
    assert set(md["dataset_sizes"]) == {"train", "val", "test"}
    assert md["dataset_sizes"]["train"] > 0 and md["dataset_sizes"]["test"] > 0
    assert "framework_version" in md
    assert isinstance(md["hardware"]["cpu"]["model"], str) and md["hardware"]["cpu"]["model"]


def test_index_row_has_effective_hparams_and_cpu(tmp_path):
    cfg = _cfg(tmp_path, sam="sam")  # rho left at its default (0.05) -- must still be logged
    run_experiment(cfg)
    row = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl")) if l.strip()][-1]
    assert row["optimizer.lr"] == 0.05          # from _cfg's explicit lr
    assert row["sam.rho"] == 0.05               # SAM's default, captured even though never set
    assert row["cpu_model"]
    assert "test_acc_at_best_val" in row and "final_test_acc" in row


def test_index_jsonl_appended(tmp_path):
    run_experiment(_cfg(tmp_path, sam="sam", seed=0))
    run_experiment(_cfg(tmp_path, sam="asam", seed=1))
    index = os.path.join(str(tmp_path), "index.jsonl")
    assert os.path.exists(index)
    rows = [json.loads(l) for l in open(index) if l.strip()]
    assert len(rows) == 2
    sams = {r["sam"] for r in rows}
    assert sams == {"sam", "asam"}
    for r in rows:
        assert "best_val_acc" in r and "optimizer" in r


def test_per_epoch_jsonl_written(tmp_path):
    cfg = _cfg(tmp_path)
    run_experiment(cfg)
    path = os.path.join(str(tmp_path), cfg.run_id() + ".jsonl")
    assert os.path.exists(path)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    assert len(rows) == 4


_TIMING = {"seconds", "train_seconds", "samples_per_sec", "tokens_per_sec"}


def test_reproducible_with_seed(tmp_path):
    """Same seed, same config, on the CPU: every logged number of every epoch is identical."""
    a = run_experiment(_cfg(tmp_path / "a", seed=0, sam="sam"))
    b = run_experiment(_cfg(tmp_path / "b", seed=0, sam="sam"))
    strip = lambda h: [{k: v for k, v in r.items() if k not in _TIMING} for r in h]  # noqa: E731
    assert strip(a["history"]) == strip(b["history"])
    assert a["summary"]["test_acc_at_best_val"] == b["summary"]["test_acc_at_best_val"]
    c = run_experiment(_cfg(tmp_path / "c", seed=1, sam="sam"))
    assert strip(c["history"]) != strip(a["history"])          # and the seed matters


@pytest.mark.parametrize("sam,opt", [("sam", "soap"), ("mesa", "kl-soap"), ("msam", "adamw")])
def test_headline_combinations_run(tmp_path, sam, opt):
    results = run_experiment(_cfg(tmp_path, sam=sam, optimizer=opt,
                                  optimizer_hparams={"lr": 0.01}, epochs=2))
    assert len(results["history"]) == 2


def test_trainer_object_exposes_model(tmp_path):
    trainer = Trainer(_cfg(tmp_path))
    from optframework.models import count_parameters
    assert count_parameters(trainer.model) <= 11650


@pytest.mark.parametrize("model", ["mlp", "cnn", "resnet", "vit"])
def test_all_models_train_end_to_end(tmp_path, model):
    results = run_experiment(_cfg(tmp_path, model=model, epochs=2))
    assert len(results["history"]) == 2
    assert results["summary"]["num_parameters"] <= 11650
    assert all(r["train_loss"] == r["train_loss"] for r in results["history"])  # not NaN


@pytest.mark.parametrize("sam", ["erm", "sam", "asam", "looksam", "msam", "saf", "mesa"])
def test_all_sam_methods_train_end_to_end(tmp_path, sam):
    results = run_experiment(_cfg(tmp_path, sam=sam, epochs=2))
    assert len(results["history"]) == 2
    h = results["history"]
    assert all(math.isfinite(r[k]) for r in h for k in ("train_loss", "val_loss", "test_loss"))
    assert results["summary"]["best_val_acc"] > 0.5            # 4 classes: chance is 0.25


def test_zero_epochs_raises_clear_error(tmp_path):
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, epochs=0))


def test_append_line_atomically_loses_no_rows(tmp_path):
    """Concurrent appends to the shared index must not drop or interleave rows."""
    import json
    import threading

    from optframework.train import _append_line_atomically

    path = str(tmp_path / "index.jsonl")

    def worker(w):
        for j in range(25):
            _append_line_atomically(path, json.dumps({"w": w, "j": j}) + "\n")

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = [l for l in open(path) if l.strip()]
    assert len(lines) == 150  # 6 workers x 25 rows, none lost
    for l in lines:
        json.loads(l)  # every line is intact JSON, not interleaved


def test_reported_epoch_is_the_first_best_validation_epoch(tmp_path):
    """The summary reports the first epoch with the highest validation accuracy, and the test
    numbers of that epoch -- never the test split's own best."""
    res = run_experiment(_cfg(tmp_path, epochs=6, optimizer_hparams={"lr": 0.02, "weight_decay": 0.0}))
    h, s = res["history"], res["summary"]
    best = max(range(len(h)), key=lambda e: (h[e]["val_acc"], -e))
    assert s["best_epoch"] == best and s["best_val_acc"] == h[best]["val_acc"]
    assert s["test_acc_at_best_val"] == h[best]["test_acc"]


def test_learning_rate_schedule_warmup_then_cosine(tmp_path):
    """Linear warmup to the base lr, then a per-epoch cosine to min_lr."""
    tr = Trainer(_cfg(tmp_path, epochs=6, warmup_epochs=2, min_lr=0.01,
                      optimizer_hparams={"lr": 0.1, "weight_decay": 0.0}))
    lrs = [tr._lr_at(e) for e in range(6)]
    assert lrs[0] == pytest.approx(0.05) and lrs[1] == pytest.approx(0.1)        # warmup
    expected = [0.01 + 0.5 * 0.09 * (1 + math.cos(math.pi * (e - 2) / 4)) for e in range(2, 6)]
    assert lrs[2:] == pytest.approx(expected)
    assert lrs[2] == pytest.approx(0.1) and all(a > b for a, b in zip(lrs[2:], lrs[3:]))
    res = run_experiment(_cfg(tmp_path / "r", epochs=3, optimizer_hparams={"lr": 0.1}))
    assert [r["lr"] for r in res["history"]] == pytest.approx(
        [0.05 * (1 + math.cos(math.pi * e / 3)) for e in range(3)])


def test_sam_second_pass_leaves_batchnorm_statistics_alone():
    """Only the clean pass updates BatchNorm running statistics (davda54's trick)."""
    import copy

    import torch
    import torch.nn as nn

    from optframework.optimizers import build_optimizer
    from optframework.sam import build_method

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
    ref = copy.deepcopy(model)
    x, y = torch.randn(16, 5), torch.randint(0, 3, (16,))
    for name in ("sam", "looksam"):
        m = copy.deepcopy(model)
        opt = build_optimizer("sgd", m.parameters(), lr=0.0, momentum=0.0)
        build_method(name, m, opt, num_classes=3, num_train=16, device=torch.device("cpu"),
                     rho=0.5).step(x, y, nn.CrossEntropyLoss(), torch.arange(16))
        r = copy.deepcopy(ref)
        r.train()
        r(x)                                            # one forward pass at the clean weights
        assert torch.allclose(m[1].running_mean, r[1].running_mean)
        assert torch.allclose(m[1].running_var, r[1].running_var)
        assert m[1].momentum == r[1].momentum            # restored after the second pass


def test_probes_are_rng_neutral_under_augmentation(tmp_path, monkeypatch):
    """The synthetic dataset has no augmentation, so this test adds one that draws from the global
    RNG on every item: toggling the probes must still leave training bit-identical."""
    import torch

    import optframework.train as T
    from optframework.data import build_dataloaders

    class Noisy(torch.utils.data.Dataset):
        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, i):
            idx, x, y = self.base[i]
            return idx, x + 0.1 * torch.randn_like(x), y      # random augmentation

    def fake(name, **kw):
        tr, va, te, spec = build_dataloaders(name, **kw)
        loader = torch.utils.data.DataLoader(Noisy(tr.dataset), batch_size=tr.batch_size,
                                             shuffle=True, num_workers=0)
        return loader, va, te, spec

    monkeypatch.setattr(T, "build_dataloaders", fake)
    a = run_experiment(_cfg(tmp_path / "a", epochs=2, log_sharpness=True, hessian_sharpness=True))
    b = run_experiment(_cfg(tmp_path / "b", epochs=2))
    assert [r["train_loss"] for r in a["history"]] == [r["train_loss"] for r in b["history"]]
    assert [r["test_acc"] for r in a["history"]] == [r["test_acc"] for r in b["history"]]


def _append_rows(path, tag, n):
    from optframework.train import _append_line_atomically

    for j in range(n):
        _append_line_atomically(path, json.dumps({"p": tag, "j": j, "pad": "x" * 2000}) + "\n")


def test_concurrent_appends_from_processes_lose_no_rows(tmp_path):
    """Processes, not threads, appending long rows (over a pipe buffer) at once."""
    import multiprocessing as mp

    path = str(tmp_path / "index.jsonl")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_append_rows, args=(path, p, 30)) for p in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    rows = [json.loads(line) for line in open(path)]
    assert len(rows) == 120 and {(r["p"], r["j"]) for r in rows} == {
        (p, j) for p in range(4) for j in range(30)}


def _hold_lock(path, ready, release):
    from optframework.train import _lock_file

    with open(path, "a+") as f:
        _lock_file(f, True)
        f.write("held\n")
        f.flush()
        ready.set()
        release.wait(30)
        f.write("released\n")
        f.flush()
        _lock_file(f, False)


def test_append_waits_for_the_lock(tmp_path):
    """An append blocks while another process holds the index lock, so its row lands after the
    holder's last write -- this fails if the append stops taking the lock."""
    import multiprocessing as mp
    import threading

    from optframework.train import _append_line_atomically

    if os.name == "nt":
        pytest.skip("POSIX flock semantics")
    path = str(tmp_path / "index.jsonl")
    ctx = mp.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(path, ready, release))
    holder.start()
    assert ready.wait(30)
    t = threading.Thread(target=_append_line_atomically, args=(path, "mine\n"))
    t.start()
    t.join(0.5)
    assert t.is_alive()                                  # blocked on the lock
    release.set()
    t.join(30)
    holder.join(30)
    assert open(path).read().splitlines() == ["held", "released", "mine"]
