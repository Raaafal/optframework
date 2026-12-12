"""Tests for the code changes made for the supplementary study
(``SUPPLEMENTARY_RUNS.md``): the KL optimizers' routing options, diverged runs, selection per cell,
the unfinished-search guard, the launcher lock and the runner's options."""
import dataclasses
import json
import math
import os
import copy
import subprocess
import sys
import threading
import time

import pytest
import torch
import torch.nn as nn

import hpsearch
from optframework import analysis as A
from optframework import cli
from optframework import search as SR
from optframework import studies as S
from optframework.config import ExperimentConfig
from optframework.models import build_model
from optframework.optimizers import HybridOptimizer, build_optimizer, set_lr
from optframework.sam import SAM_METHODS, build_method, effective_hparams
from optframework.train import Trainer, run_experiment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(out_dir, **kw):
    base = dict(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0, epochs=3,
                batch_size=32, device="cpu", num_workers=0, augment=False, out_dir=str(out_dir),
                data_root=str(out_dir), optimizer_hparams={"lr": 0.05, "weight_decay": 0.0})
    base.update(kw)
    return ExperimentConfig(**base)


def _write(path, rows):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(path)


# -- KL routing: the matrix view of convolution kernels -------------------------------------------
def _kl_share(opt, model):
    kl = sum(p.numel() for p in opt.optimizers[0].param_groups[0]["params"])
    return kl / sum(p.numel() for p in model.parameters())


@pytest.mark.requires_kl
@pytest.mark.parametrize("channels,size", [(3, 32), (1, 28)])
def test_matrix_view_routes_every_conv_kernel_to_kl_whatever_the_input_channels(channels, size):
    model = build_model("cnn", channels, 10, size)
    published = build_optimizer("kl-soap", model.parameters(), lr=1e-3)
    viewed = build_optimizer("kl-soap", model.parameters(), lr=1e-3, kernel_view="matrix")
    kernels = [p for p in model.parameters() if p.dim() == 4]
    assert len(viewed.views) == len(kernels) and not published.views
    # Each kernel is held as the (out, in*kh*kw) matrix, on the kernel's own storage.
    for p, q in viewed.views:
        assert q.shape == (p.shape[0], p[0].numel()) and q.data_ptr() == p.data_ptr()
    # With the view only the 1-D tensors are left to the AdamW fallback.
    assert all(p.dim() == 1 for p in viewed.optimizers[1].param_groups[0]["params"])
    assert _kl_share(viewed, model) > 0.95 > 0.1 > _kl_share(published, model)


@pytest.mark.requires_kl
@pytest.mark.parametrize("name", ["kl-soap", "kl-shampoo"])
def test_matrix_view_trains_the_kernels_and_clears_their_gradients(name):
    torch.manual_seed(0)
    model = build_model("cnn", 3, 10, 32)
    before = [p.detach().clone() for p in model.parameters()]
    opt = build_optimizer(name, model.parameters(), lr=3e-3, kernel_view="matrix")
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    losses = []
    for _ in range(8):
        opt.zero_grad()
        assert all(p.grad is None for p in model.parameters())
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert losses[-1] < losses[0]
    opt.zero_grad(set_to_none=False)                 # the other way of clearing
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())


@pytest.mark.requires_kl
@pytest.mark.parametrize("name", ["kl-soap", "kl-shampoo"])
@pytest.mark.parametrize("model_name,channels,size", [
    ("mlp", 3, 32), ("cnn", 1, 28), ("resnet", 3, 32), ("resnet", 1, 28), ("vit", 3, 32),
    ("vit", 1, 28)])
def test_matrix_view_takes_a_step_on_every_model_of_the_study(name, model_name, channels, size):
    """Every task of the supplementary study: all weights but the vectors (biases, normalisation
    weights, the ViT's class token) go to the KL optimizer, and a few steps leave every tensor
    changed and finite."""
    torch.manual_seed(0)
    model = build_model(model_name, channels, 10, size)
    before = [p.detach().clone() for p in model.parameters()]
    opt = build_optimizer(name, model.parameters(), lr=1e-3, precondition_frequency=2,
                          kernel_view="matrix")
    assert all(p.squeeze().dim() <= 1 for p in opt.optimizers[-1].param_groups[0]["params"])
    assert _kl_share(opt, model) > 0.9
    x, y = torch.randn(8, channels, size, size), torch.randint(0, 10, (8,))
    for _ in range(4):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    assert all(torch.isfinite(p).all() and not torch.equal(b, p)
               for b, p in zip(before, model.parameters()))


class _MatrixConv(nn.Module):
    """A convolution whose kernel is stored as the ``(out, in*kh*kw)`` matrix."""

    def __init__(self, conv):
        super().__init__()
        self.shape = tuple(conv.weight.shape)
        self.weight = nn.Parameter(conv.weight.detach().reshape(self.shape[0], -1).clone())
        self.bias = nn.Parameter(conv.bias.detach().clone())
        self.padding = conv.padding

    def forward(self, x):
        return nn.functional.conv2d(x, self.weight.view(self.shape), self.bias,
                                    padding=self.padding)


@pytest.mark.requires_kl
@pytest.mark.parametrize("name", ["kl-soap", "kl-shampoo"])
@pytest.mark.parametrize("sam", sorted(SAM_METHODS))
def test_matrix_view_is_the_optimizer_on_kernels_stored_as_matrices(name, sam):
    """``kernel_view="matrix"`` is a way of routing, not another algorithm: under every sharpness
    method (which perturbs, restores and averages the 4-D kernels) the run equals, bit for bit,
    the published routing applied to a network whose kernels are stored as matrices."""
    torch.manual_seed(0)
    kernels = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(6, 8, 3, padding=1), nn.ReLU(), nn.Flatten(),
                            nn.Linear(8 * 8 * 8, 10))
    matrices = copy.deepcopy(kernels)
    matrices[0], matrices[3] = _MatrixConv(kernels[0]), _MatrixConv(kernels[3])
    data = [(torch.arange(16 * i, 16 * i + 16), torch.randn(16, 3, 16, 16),
             torch.randint(0, 10, (16,))) for i in range(3)]
    hp = {"saf": {"lookback": 1, "kl_start_epoch": 0}, "mesa": {"kl_start_epoch": 0},
          "looksam": {"k": 2}}.get(sam, {})
    runs = []
    for net, view in ((kernels, "matrix"), (matrices, "none")):
        opt = build_optimizer(name, net.parameters(), lr=1e-2, weight_decay=1e-2,
                              precondition_frequency=2, kernel_view=view)
        method = build_method(sam, net, opt, num_classes=10, num_train=48, **hp)
        losses = []
        for epoch in range(3):                    # SAF's and MESA's KL term is active from 1
            method.set_epoch(epoch)
            for idx, x, y in data:
                losses.append(method.step(x, y, nn.CrossEntropyLoss(), idx)[0])
        runs.append((losses, [p.detach().reshape(-1) for p in net.parameters()]))
    (loss_a, weights_a), (loss_b, weights_b) = runs
    assert loss_a == loss_b and all(math.isfinite(v) for v in loss_a)
    assert all(torch.equal(a, b) for a, b in zip(weights_a, weights_b))


@pytest.mark.requires_kl
def test_default_kl_routing_is_the_published_one():
    """Without the options the builder routes and builds exactly as before: no views, and one
    learning rate and weight decay in every group."""
    model = build_model("resnet", 3, 10, 32)
    opt = build_optimizer("kl-shampoo", model.parameters(), lr=2e-3, weight_decay=0.05)
    assert isinstance(opt, HybridOptimizer) and opt.views == []
    assert all(g["lr"] == 2e-3 and g["weight_decay"] == 0.05 and "lr_scale" not in g
               for g in opt.param_groups)
    assert all(p.dim() == 4 or p.dim() == 1 for p in opt.optimizers[1].param_groups[0]["params"])


@pytest.mark.requires_kl
def test_kernel_view_and_fallback_values_are_validated():
    model = nn.Linear(4, 3)
    with pytest.raises(ValueError, match="kernel_view"):
        build_optimizer("kl-soap", model.parameters(), kernel_view="3d")
    with pytest.raises(ValueError, match="fallback_lr"):
        build_optimizer("kl-soap", model.parameters(), fallback_lr=0.0)
    with pytest.raises(ValueError, match="fallback_weight_decay"):
        build_optimizer("kl-soap", model.parameters(), fallback_weight_decay=-1.0)


# -- KL fallback with its own settings, and the schedule that keeps them -------------------------
@pytest.mark.requires_kl
def test_fallback_keeps_its_own_rate_and_weight_decay_through_the_schedule(tmp_path):
    model = build_model("cnn", 3, 10, 32)
    opt = build_optimizer("kl-soap", model.parameters(), lr=0.02, weight_decay=0.06,
                          fallback_lr=0.005, fallback_weight_decay=1e-4)
    kl, fb = opt.param_groups[0], opt.param_groups[-1]
    assert (kl["lr"], kl["weight_decay"]) == (0.02, 0.06)
    assert (fb["lr"], fb["weight_decay"]) == (0.005, 1e-4) and fb["lr_scale"] == 0.25
    set_lr(opt, 0.01)                                   # the trainer's rate for some epoch
    assert kl["lr"] == 0.01 and fb["lr"] == pytest.approx(0.0025)

    res = run_experiment(_cfg(tmp_path, model="cnn", optimizer="kl-soap", optimizer_hparams={
        "lr": 0.02, "weight_decay": 0.0, "fallback_lr": 0.005, "fallback_weight_decay": 1e-4}))
    groups = res["metadata"]["effective_optimizer_param_groups"]
    assert groups[0]["lr"] == 0.02 and groups[-1]["lr"] == 0.005
    row = json.loads(open(tmp_path / "index.jsonl").readline())
    assert row["optimizer.lr"] == 0.02 and row["fallback.lr"] == 0.005
    assert row["fallback.weight_decay"] == 1e-4
    assert [r["lr"] for r in res["history"]] == pytest.approx(
        [0.01 * (1 + math.cos(math.pi * e / 3)) for e in range(3)])


def test_set_lr_writes_the_rate_itself_into_groups_without_a_scale():
    opt = build_optimizer("adamw", nn.Linear(3, 2).parameters(), lr=0.1)
    set_lr(opt, 0.0123456789)
    assert [g["lr"] for g in opt.param_groups] == [0.0123456789]


@pytest.mark.requires_kl
def test_a_fallback_without_a_kl_group_is_the_scheduled_group():
    """A model with no KL-eligible tensor: the fallback is the only group, runs at fallback_lr and
    must not be scaled a second time."""
    bias_only = [nn.Parameter(torch.zeros(5))]
    opt = build_optimizer("kl-soap", bias_only, lr=0.02, fallback_lr=0.005)
    assert opt.param_groups[0]["lr"] == 0.005 and "lr_scale" not in opt.param_groups[0]


def test_run_records_how_the_weights_are_split_between_groups(tmp_path):
    md = run_experiment(_cfg(tmp_path, epochs=1))["metadata"]
    sizes = md["optimizer_param_group_sizes"]
    assert sum(g["parameters"] for g in sizes) == md["num_parameters"]
    assert len(sizes) == len(md["effective_optimizer_param_groups"])


# -- diverged runs ---------------------------------------------------------------------------------
def test_a_diverged_run_stops_and_is_recorded_without_a_result(tmp_path):
    res = run_experiment(_cfg(tmp_path, optimizer="sgd", epochs=6,
                              optimizer_hparams={"lr": 1e12, "momentum": 0.0}))
    s = res["summary"]
    assert s["diverged"] is True and s["epochs_completed"] == len(res["history"]) < 6
    assert math.isnan(s["best_val_acc"]) and math.isnan(s["test_acc_at_best_val"])
    assert s["best_epoch"] == -1 and "not finite" in s["divergence"]
    # The run is complete: it has its record and its index row, and a resume skips it.
    row = json.loads(open(tmp_path / "index.jsonl").readline())
    assert row["diverged"] is True and math.isnan(row["test_acc_at_best_val"])
    done = SR.CompletedRuns([_cfg(tmp_path, optimizer="sgd", epochs=6,
                                  optimizer_hparams={"lr": 1e12, "momentum": 0.0})])
    assert _cfg(tmp_path, optimizer="sgd", epochs=6,
                optimizer_hparams={"lr": 1e12, "momentum": 0.0}) in done
    # Its pass counts are those of the steps it took.
    assert s["forward_passes_per_step"] == pytest.approx(1.0)


def test_a_normal_run_reports_as_before_and_is_not_diverged(tmp_path):
    res = run_experiment(_cfg(tmp_path))
    s, h = res["summary"], res["history"]
    best = max(range(len(h)), key=lambda e: (h[e]["val_acc"], -e))
    assert s["diverged"] is False and s["epochs_completed"] == 3
    assert (s["best_epoch"], s["best_val_acc"]) == (best, h[best]["val_acc"])
    assert s["test_acc_at_best_val"] == h[best]["test_acc"]
    assert s["final_train_loss"] == h[-1]["train_loss"]
    assert "diverged_epoch" not in s


def test_a_step_error_with_finite_weights_is_raised_not_called_divergence(tmp_path):
    tr = Trainer(_cfg(tmp_path))

    def broken(*a, **k):
        raise RuntimeError("out of memory")

    tr.method.step = broken
    with pytest.raises(RuntimeError, match="out of memory"):
        tr.fit()


def test_a_step_error_with_lost_weights_is_a_divergence(tmp_path):
    tr = Trainer(_cfg(tmp_path))

    def broken(*a, **k):
        with torch.no_grad():
            next(tr.model.parameters()).fill_(float("nan"))
        raise RuntimeError("linalg.eigh: the algorithm failed to converge")

    tr.method.step = broken
    s = tr.fit()["summary"]
    assert s["diverged"] and s["diverged_epoch"] == 0 and "eigh" in s["divergence"]
    assert s["epochs_completed"] == 0 and math.isnan(s["final_train_loss"])


def test_a_failed_matrix_decomposition_is_a_divergence_even_with_finite_weights(tmp_path):
    """A preconditioner statistic can overflow while the weights are still finite; the
    decomposition then fails on every rerun, so the run is recorded, not retried."""
    tr = Trainer(_cfg(tmp_path))
    real, calls = tr.method.step, {"n": 0}

    def step(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge")
        return real(*a, **k)

    tr.method.step = step
    s = tr.fit()["summary"]
    assert s["diverged"] and "matrix decomposition in the optimizer failed" in s["divergence"]
    assert math.isnan(s["best_val_acc"]) and s["epochs_completed"] == 0
    assert all(torch.isfinite(p).all() for p in tr.model.parameters())


def test_a_step_error_with_lost_optimizer_statistics_is_a_divergence(tmp_path):
    """A statistic the optimizer keeps can overflow while the weights and gradients are still
    finite. Whatever the step raises then (a GPU library's own error for a decomposition that
    did not converge, say) is what this configuration computes, not a fault of the machine."""
    tr = Trainer(_cfg(tmp_path, optimizer="sgd",
                      optimizer_hparams={"lr": 0.05, "momentum": 0.9}))
    real, calls = tr.method.step, {"n": 0}

    def step(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            buffers = [st["momentum_buffer"] for st in tr.optimizer.state.values()
                       if st.get("momentum_buffer") is not None]
            buffers[0].fill_(float("inf"))
            raise RuntimeError("cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED")
        return real(*a, **k)

    tr.method.step = step
    s = tr.fit()["summary"]
    assert s["diverged"] and "non-finite optimizer statistics" in s["divergence"]
    assert "CUSOLVER_STATUS_EXECUTION_FAILED" in s["divergence"] and s["diverged_epoch"] == 0


@pytest.mark.parametrize("optimizer,hp", [
    ("adamw", {}), ("sgd", {"momentum": 0.9}), ("soap", {}),
    pytest.param("kl-soap", {"kernel_view": "matrix"}, marks=pytest.mark.requires_kl),
    pytest.param("kl-shampoo", {"kernel_view": "matrix"}, marks=pytest.mark.requires_kl)])
def test_the_state_of_a_working_optimizer_is_finite(tmp_path, optimizer, hp):
    """The check that tells divergence from another error reads every tensor the optimizer
    keeps: it must find them, and must find nothing wrong with a run that works."""
    tr = Trainer(_cfg(tmp_path, optimizer=optimizer, model="cnn", optimizer_hparams=hp))
    assert tr._optimizer_state_is_finite()
    for n, (idx, x, y) in enumerate(tr.train_loader):
        tr._step(x, y, idx)
        if n == 2:
            break
    assert tr._optimizer_state_is_finite()
    assert tr._numerical_failure(RuntimeError("out of memory")) is None
    assert "matrix decomposition" in tr._numerical_failure(torch.linalg.LinAlgError("eigh"))

    def tensors(obj):
        if torch.is_tensor(obj):
            return [obj]
        values = obj.values() if isinstance(obj, dict) else obj
        return [t for v in values for t in tensors(v)] if isinstance(obj, (dict, list, tuple)) \
            else []

    kept = [t for t in tensors(tr.optimizer.state_dict()) if t.is_floating_point()]
    assert kept                                              # the statistics are found
    kept[-1].view(-1)[0] = float("nan")
    assert not tr._optimizer_state_is_finite()
    assert "optimizer statistics" in tr._numerical_failure(RuntimeError("anything"))


def test_a_run_without_one_finite_validation_loss_is_recorded_as_diverged(tmp_path, monkeypatch):
    """It trained to the end, and it has no result: it is counted with the diverged runs, not
    with the runs that have an accuracy."""
    tr = Trainer(_cfg(tmp_path, epochs=2))
    monkeypatch.setattr(tr, "_evaluate", lambda loader: (float("nan"), 0.1))
    s = tr.fit()["summary"]
    assert s["diverged"] is True and s["epochs_completed"] == 2 and s["diverged_epoch"] == 1
    assert s["divergence"] == "no epoch had a finite validation loss"
    assert math.isnan(s["best_val_acc"]) and math.isnan(s["test_acc_at_best_val"])
    assert json.loads(open(tmp_path / "index.jsonl").readline())["diverged"] is True


def test_accuracy_from_a_non_finite_evaluation_is_missing(tmp_path, monkeypatch):
    tr = Trainer(_cfg(tmp_path, epochs=2))
    calls = {"n": 0}
    real = tr._evaluate

    def evaluate(loader):
        calls["n"] += 1
        loss, acc = real(loader)
        return (float("nan"), acc) if calls["n"] <= 2 else (loss, acc)   # epoch 0: val and test

    monkeypatch.setattr(tr, "_evaluate", evaluate)
    res = tr.fit()
    assert math.isnan(res["history"][0]["val_acc"]) and math.isnan(res["history"][0]["test_acc"])
    assert res["summary"]["best_epoch"] == 1 and res["summary"]["diverged"] is False


# -- selection: diverged seeds, minimising, cells -------------------------------------------------
def _row(**kw):
    r = {"run_id": f"r{_row.n}", "sam": "sam", "optimizer": "adamw", "model": "cnn",
         "dataset": "cifar10", "seed": 0, "epochs": 5, "best_val_acc": 0.5,
         "test_acc_at_best_val": 0.5}
    r.update(kw)
    _row.n += 1
    return r


_row.n = 0


def test_a_configuration_that_lost_a_seed_is_not_selected_over_a_complete_one(tmp_path):
    rows = [_row(seed=s, best_val_acc=v, **{"sam.rho": 0.5})
            for s, v in enumerate([0.95, 0.96, float("nan")])]          # diverged in one seed
    rows += [_row(seed=s, best_val_acc=0.80, **{"sam.rho": 0.05}) for s in range(3)]
    best = A.select_best(A.load(_write(tmp_path / "i.jsonl", rows)))
    assert best.iloc[0]["sam.rho"] == 0.05 and best.iloc[0]["n_configs"] == 2
    # If every configuration lost a seed, the best of those that lost the fewest wins.
    rows[3]["best_val_acc"] = float("nan")
    rows[4]["best_val_acc"] = float("nan")
    best = A.select_best(A.load(_write(tmp_path / "j.jsonl", rows)))
    assert best.iloc[0]["sam.rho"] == 0.5


def test_best_config_rule():
    assert A._best_config([0.5, 0.9, 0.7], [0, 0, 0]) == 1
    assert A._best_config([0.5, 0.9, 0.7], [0, 1, 0]) == 2
    assert A._best_config([0.5, 0.9, 0.7], [0, 0, 0], lower_is_better=True) == 0
    assert A._best_config([float("nan"), 0.2], [3, 1]) == 1
    assert A._best_config([float("nan"), float("nan")], [1, 1]) == 0
    assert A._best_config([0.7, 0.7], [0, 0]) == 0                       # first on an exact tie


def test_select_best_can_minimise(tmp_path):
    rows = [_row(seed=s, val_ppl_at_best_val=v, **{"sam.rho": rho})
            for rho, v in ((0.1, 20.0), (0.2, 18.0), (0.3, 19.0)) for s in range(2)]
    df = A.load(_write(tmp_path / "i.jsonl", rows))
    assert A.select_best(df, select_metric="val_ppl_at_best_val",
                         lower_is_better=True).iloc[0]["sam.rho"] == 0.2
    assert A.select_best(df, select_metric="val_ppl_at_best_val").iloc[0]["sam.rho"] == 0.1


def test_select_tuned_selects_within_a_cell_and_refuses_to_pool(tmp_path):
    """One method under two base optimizers and on two tasks: each cell has its own winner, and
    without naming the cell there is none."""
    rows = []
    for opt, model, good in (("adamw", "cnn", 0.01), ("soap", "cnn", 0.1), ("adamw", "mlp", 1.0)):
        for rho in (0.01, 0.1, 1.0):
            for seed in range(2):
                rows.append(_row(optimizer=opt, model=model, seed=seed,
                                 best_val_acc=0.9 if rho == good else 0.5,
                                 # the test score points the other way: it must play no part
                                 test_acc_at_best_val=0.1 if rho == good else 0.99,
                                 **{"sam.rho": rho}))
    idx = _write(tmp_path / "index.jsonl", rows)
    pick = lambda **where: S.select_tuned(idx, "sam", ["sam"], where=where)["sam"]["rho"]  # noqa: E731
    assert pick(optimizer="adamw", model="cnn") == 0.01
    assert pick(optimizer="soap", model="cnn") == 0.1
    assert pick(optimizer="adamw", model="mlp") == 1.0
    with pytest.raises(ValueError, match="3 cells"):
        S.select_tuned(idx, "sam", ["sam"])
    assert S.select_tuned(idx, "sam", ["sam"], where={"optimizer": "sgd"}) == {}


def test_select_tuned_on_a_single_cell_index_is_unchanged(tmp_path):
    rows = [_row(seed=s, best_val_acc=v, **{"sam.rho": rho})
            for rho, v in ((0.05, 0.7), (0.5, 0.6)) for s in range(2)]
    idx = _write(tmp_path / "index.jsonl", rows)
    assert S.select_tuned(idx, "sam", ["sam"]) == {"sam": {"rho": 0.05}}


def test_published_vision_selections_are_what_they_were():
    """The selection code changed; the committed searches must still select the published values."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(root, "results", "opt_search", "index.jsonl")):
        pytest.skip("committed results not present")
    p = S.PRESETS["publication_full"]
    opt = S.select_tuned(os.path.join(root, "results/opt_search/index.jsonl"), "optimizer",
                         p.optimizers)
    sam = S.select_tuned(os.path.join(root, "results/sam_search/index.jsonl"), "sam", p.sams)
    assert opt["adamw"] == pytest.approx({"lr": 0.010953035629187006,
                                          "weight_decay": 3.5829684456959635e-05})
    assert opt["kl-shampoo"]["init_factor"] == pytest.approx(0.8049704970758738)
    assert opt["soap"]["precondition_frequency"] == 1 and opt["soap"]["betas"] == [0.95, 0.95]
    assert sam["sam"] == pytest.approx({"rho": 0.003917648893084236})
    assert sam["saf"] == {"reinforce": pytest.approx(0.03030262491211869), "temperature": 3.0,
                          "lookback": 3, "kl_start_epoch": 5}
    assert sam["mesa"]["ema_decay"] == 0.99 and sam["looksam"]["k"] == 2


# -- SAF: a selection is compared with the values the method ran with ----------------------------
def test_effective_hparams_only_changes_safs_start_epoch():
    assert effective_hparams("saf", {"lookback": 3, "kl_start_epoch": 1, "reinforce": 0.1}) == {
        "lookback": 3, "kl_start_epoch": 3, "reinforce": 0.1}
    assert effective_hparams("saf", {"lookback": 2})["kl_start_epoch"] == 2
    assert effective_hparams("saf", {"reinforce": 0.2}) == {"reinforce": 0.2}
    assert effective_hparams("mesa", {"kl_start_epoch": 0}) == {"kl_start_epoch": 0}


def test_a_saf_selection_read_back_from_the_index_is_current(tmp_path):
    study = S.study_sam_search(S.PRESETS["quick"], S.study_dir(str(tmp_path), "sam_search"),
                               {"lr": 3e-3})
    trials = [c.sam_hparams for c in study.configs if c.sam == "saf"]
    trial = next(t for t in trials if t["lookback"] > t["kl_start_epoch"])
    recorded = effective_hparams("saf", trial)           # what the index, and so a selection, holds
    assert recorded != trial
    assert hpsearch._is_current(recorded, study, "sam", "saf", "vision")
    assert hpsearch._is_current(trial, study, "sam", "saf", "vision")
    assert not hpsearch._is_current({**recorded, "reinforce": 123.0}, study, "sam", "saf", "vision")


# -- an unfinished search does not feed later studies --------------------------------------------
def _index_rows(study, val=0.5, skip=0):
    rows = []
    for i, c in enumerate(study.configs[skip:]):
        target = "sam" if c.sam != "erm" and c.sam_hparams else "optimizer"
        hp = c.sam_hparams if target == "sam" else c.optimizer_hparams
        rows.append(dict(run_id=c.run_id(), sam=c.sam, optimizer=c.optimizer, model=c.model,
                         dataset=c.dataset, seed=c.seed, epochs=c.epochs,
                         best_val_acc=val + 0.001 * i, test_acc_at_best_val=val,
                         **{f"{target}.{k}": v for k, v in hp.items()}))
    return rows


def test_headline_refuses_the_winners_of_an_unfinished_search(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hpsearch, "run_configs",
                        lambda configs, **kw: [(c.run_id(), 0) for c in configs])
    # The preset as the launcher builds it below: the device is part of every run id.
    p = dataclasses.replace(S.PRESETS["quick"], common={**S.PRESETS["quick"].common,
                                                        "device": "cpu"})
    s_opt = S.study_opt_search(p, S.study_dir(str(tmp_path), "opt_search"))
    _write(os.path.join(s_opt.out_dir, "index.jsonl"), _index_rows(s_opt, skip=3))
    argv = ["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
            "--no-figures", "--only", "headline", "--allow-default-hparams"]
    with pytest.raises(SystemExit, match="unfinished search: 3 of the"):
        hpsearch.main(argv)
    assert not os.path.exists(tmp_path / "selection.json")
    assert hpsearch.main(argv + ["--keep-going"]) == 0
    assert "provisional winners" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "selection.json")      # provisional: still not frozen


def test_an_unfinished_search_does_not_hold_the_studies_that_do_not_build_on_it(
        tmp_path, monkeypatch, capsys):
    """Only the sharpness studies and the headline are built on the search's winner."""
    monkeypatch.setattr(hpsearch, "run_configs",
                        lambda configs, **kw: [(c.run_id(), 0) for c in configs])
    p = dataclasses.replace(S.PRESETS["quick"], common={**S.PRESETS["quick"].common,
                                                        "device": "cpu"})
    s_opt = S.study_opt_search(p, S.study_dir(str(tmp_path), "opt_search"))
    _write(os.path.join(s_opt.out_dir, "index.jsonl"), _index_rows(s_opt, skip=3))
    base = ["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
            "--no-figures", "--keep-going"]
    for study in ("lr_sensitivity", "interaction", "opt_search"):
        hpsearch.main(base + ["--only", study])
        assert "unfinished search" not in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "selection.json")       # provisional: never frozen
    for study in ("rho_sensitivity", "sam_search"):
        with pytest.raises(SystemExit, match="unfinished search: 3 of the"):
            hpsearch.main([a for a in base if a != "--keep-going"] + ["--only", study])


def test_settings_not_taken_from_a_search_are_not_held_to_it(tmp_path, monkeypatch, capsys):
    """--allow-default-hparams on a directory without any search: nothing is selected from a
    search, so the guard for unfinished searches has nothing to refuse."""
    monkeypatch.setattr(hpsearch, "run_configs",
                        lambda configs, **kw: [(c.run_id(), 0) for c in configs])
    assert hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                          "--no-figures", "--only", "rho_sensitivity,headline",
                          "--allow-default-hparams"]) == 0
    assert "unfinished search" not in capsys.readouterr().out


# -- one launcher per results directory ------------------------------------------------------------
def test_launcher_lock_is_exclusive_and_released(tmp_path):
    with SR.launcher_lock(str(tmp_path)) as path:
        assert json.load(open(path))["pid"] == os.getpid()
        with pytest.raises(SR.LauncherBusy, match="another launcher is running"):
            with SR.launcher_lock(str(tmp_path)):
                pass
    with SR.launcher_lock(str(tmp_path)):            # released: can be taken again
        pass


def test_hpsearch_run_takes_the_lock_and_a_dry_run_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(hpsearch, "run_configs",
                        lambda configs, **kw: [(c.run_id(), 0) for c in configs])
    argv = ["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
            "--no-figures", "--only", "lr_sensitivity", "--allow-default-hparams"]
    with SR.launcher_lock(str(tmp_path)):
        with pytest.raises(SystemExit, match="another launcher is running"):
            hpsearch.main(argv)
        assert hpsearch.main(argv + ["--dry-run"]) == 0
    assert hpsearch.main(argv) == 0


# -- the runner's options --------------------------------------------------------------------------
def test_runner_keeps_the_output_of_failed_runs_only_and_reports_each_result(tmp_path, monkeypatch):
    seen = []

    def fake_call(cmd, env, limit, stdout=None):
        seen.append((limit, env.get(cli._PARENT_ENV)))
        cfg = json.load(open(cmd[-1]))
        stdout.write(f"output of seed {cfg['seed']}\n")
        return cfg["seed"]                                      # seed 0 succeeds, seed 1 fails

    monkeypatch.setattr(cli, "_call", fake_call)
    results = []
    cfgs = [_cfg(tmp_path, seed=0), _cfg(tmp_path, seed=1)]
    logs = tmp_path / "logs"
    out = SR.run_configs(cfgs, workers=2, resume=False, progress=False, timeout=77,
                         log_dir=str(logs), die_with_parent=True,
                         on_result=lambda c, code, sec: results.append((c.seed, code)))
    assert sorted(out) == sorted([(cfgs[0].run_id(), 0), (cfgs[1].run_id(), 1)])
    assert sorted(results) == [(0, 0), (1, 1)]
    assert os.listdir(logs) == [cfgs[1].run_id() + ".log"]
    assert "output of seed 1" in open(logs / (cfgs[1].run_id() + ".log")).read()
    assert all(t == 77 and parent == str(os.getpid()) for t, parent in seen)


def test_a_run_at_its_time_limit_is_killed_and_reported_as_124(tmp_path):
    env = dict(os.environ)
    t0 = time.time()
    assert cli._call([sys.executable, "-c", "import time; time.sleep(120)"], env, 0.5) == 124
    assert time.time() - t0 < 60
    assert cli._call([sys.executable, "-c", "raise SystemExit(7)"], env, 60) == 7
    with open(tmp_path / "out.log", "w") as f:
        code = "import sys; print('to stdout'); print('to stderr', file=sys.stderr)"
        assert cli._call([sys.executable, "-c", code], env, 60, stdout=f) == 0
    assert sorted(open(tmp_path / "out.log").read().splitlines()) == ["to stderr", "to stdout"]


def test_a_child_that_cannot_be_killed_does_not_hold_its_launcher(monkeypatch, capsys):
    """A process stuck in a driver call does not end when it is killed; waiting for it without
    a limit would stop the whole study."""
    waits = []

    class Stuck:
        pid, killed = 4242, 0

        def wait(self, timeout=None):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("x", timeout)

        def kill(self):
            Stuck.killed += 1

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: Stuck())
    assert cli._call(["x"], {}, 5) == 124
    assert Stuck.killed == 1 and waits == [5, cli._REAP_SECONDS]
    assert "did not end" in capsys.readouterr().out


def test_the_output_of_every_failed_attempt_is_kept(tmp_path, monkeypatch):
    cfg, codes = _cfg(tmp_path), iter([1, 137, 0])

    def fake_call(cmd, env, limit, stdout=None):
        code = next(codes)
        stdout.write(f"ended with {code}\n")
        return code

    monkeypatch.setattr(cli, "_call", fake_call)
    logs = tmp_path / "logs"
    assert [cli._run_subprocess(cfg, log_dir=str(logs))[1] for _ in range(3)] == [1, 137, 0]
    rid = cfg.run_id()
    assert sorted(os.listdir(logs)) == [f"{rid}.attempt1.log", f"{rid}.attempt2.log"]
    assert open(logs / f"{rid}.attempt1.log").read() == "ended with 1\n"
    assert open(logs / f"{rid}.attempt2.log").read() == "ended with 137\n"


def test_run_configs_can_stop_starting_runs_and_survive_one_it_cannot_launch(tmp_path,
                                                                             monkeypatch):
    stop = threading.Event()
    started, reported = [], []

    def fake(config, gpu=None, threads=None, **kw):
        started.append(config.seed)
        if config.seed == 1:
            stop.set()
        return config.run_id(), 0

    monkeypatch.setattr(cli, "_run_subprocess", fake)
    cfgs = [_cfg(tmp_path, seed=seed) for seed in range(5)]
    out = SR.run_configs(cfgs, workers=1, resume=False, progress=False, stop=stop,
                         on_result=lambda c, code, sec: reported.append(c.seed))
    assert started == [0, 1] == reported
    assert out == [(c.run_id(), 0) for c in cfgs[:2]] + [(c.run_id(), SR.NOT_STARTED)
                                                         for c in cfgs[2:]]

    def cannot(config, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "_run_subprocess", cannot)
    with pytest.raises(OSError):                         # as before, unless asked otherwise
        SR.run_configs(cfgs[:1], workers=1, resume=False, progress=False)
    out = SR.run_configs(cfgs[:2], workers=1, resume=False, progress=False, catch_errors=True,
                         on_result=lambda c, code, sec: reported.append(code))
    assert [code for _, code in out] == ["launch error: OSError"] * 2 == reported[-2:]


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"      # a zombie has ended
    except OSError:
        return False


def test_a_killed_launcher_takes_its_runs_with_it(tmp_path):
    """The real thing: a launcher is killed outright and the run it started ends too."""
    if not sys.platform.startswith("linux"):
        pytest.skip("prctl is Linux-only")
    pid_file = tmp_path / "run.pid"
    run = ("import os, time\n"
           "from optframework import cli\n"
           "cli._die_with_parent()\n"
           f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
           "time.sleep(300)\n")
    launcher = ("import os, subprocess, sys, time\n"
                "from optframework import cli\n"
                "env = {**os.environ, cli._PARENT_ENV: str(os.getpid())}\n"
                f"subprocess.Popen([sys.executable, '-c', {run!r}], env=env)\n"
                "time.sleep(300)\n")
    proc = subprocess.Popen([sys.executable, "-c", launcher],
                            env={**os.environ, "PYTHONPATH": ROOT})
    pid = None
    try:
        deadline = time.time() + 120
        while not (pid_file.exists() and pid_file.read_text().strip()):
            assert time.time() < deadline and proc.poll() is None, "the run did not start"
            time.sleep(0.1)
        pid = int(pid_file.read_text())
        assert _alive(pid)
        proc.kill()
        proc.wait()
        deadline = time.time() + 30
        while _alive(pid) and time.time() < deadline:
            time.sleep(0.1)
        assert not _alive(pid)
    finally:
        proc.kill()
        if pid and _alive(pid):
            os.kill(pid, 9)


def test_a_plain_run_is_not_tied_to_its_launcher(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setenv(cli._PARENT_ENV, "12345")               # inherited from an outer launcher
    monkeypatch.setattr(cli, "_call", lambda cmd, env, limit, stdout=None: seen.update(env) or 0)
    cli._run_subprocess(_cfg(tmp_path))
    assert cli._PARENT_ENV not in seen


def test_die_with_parent_refuses_to_start_under_another_parent(monkeypatch):
    monkeypatch.delenv(cli._PARENT_ENV, raising=False)
    cli._die_with_parent()                                      # not asked for: nothing happens
    if not sys.platform.startswith("linux"):
        pytest.skip("prctl is Linux-only")
    child = subprocess.run(
        [sys.executable, "-c",
         "from optframework import cli; cli._die_with_parent(); print('started')"],
        env={**os.environ, cli._PARENT_ENV: "1",
             "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))},
        capture_output=True, text=True)
    assert child.returncode != 0 and "started" not in child.stdout
    assert "is gone" in child.stderr
