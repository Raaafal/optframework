"""Tests for the training loop, the methods and the optimizers: guards, exact restores,
strict hyperparameters, evaluation losses and records."""
import hashlib
import io
import json
import os
import warnings

import pytest
import torch
import torch.nn as nn

from optframework import fetch_kl
from optframework import optimizers as O
from optframework import sam as S
from optframework.config import ExperimentConfig
from optframework.optimizers import HybridOptimizer, build_optimizer
from optframework.train import Trainer, _LMLoss, _resolve_device, run_experiment


def _cfg(out_dir, **kw):
    base = dict(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0, epochs=2,
                batch_size=32, device="cpu", num_workers=0, augment=False, out_dir=str(out_dir),
                data_root=str(out_dir), optimizer_hparams={"lr": 0.05, "weight_decay": 0.0})
    base.update(kw)
    return ExperimentConfig(**base)


# -- a non-finite first gradient no longer breaks the second-order optimizers ---------------------
@pytest.mark.parametrize("name", ["soap", pytest.param("kl-soap", marks=pytest.mark.requires_kl),
                                  pytest.param("kl-shampoo", marks=pytest.mark.requires_kl)])
def test_non_finite_first_gradient_then_training_continues(name):
    w = nn.Parameter(torch.randn(8, 6))
    opt = build_optimizer(name, [w], lr=1e-2)
    w.grad = torch.full_like(w, float("nan"))
    opt.step()
    before = w.detach().clone()
    for _ in range(3):
        w.grad = torch.randn_like(w)
        opt.step()
    assert torch.isfinite(w).all() and not torch.equal(w, before)


# -- perturbations are undone exactly ---------------------------------------------------------------
@pytest.mark.parametrize("method", ["sam", "asam", "looksam", "msam"])
def test_zero_lr_leaves_weights_bit_identical(method, synth, tiny_mlp):
    train_loader, _, spec = synth
    opt = build_optimizer("sgd", tiny_mlp.parameters(), lr=0.0, momentum=0.0)
    m = S.build_method(method, tiny_mlp, opt, num_classes=4, num_train=128,
                       device=torch.device("cpu"), **({"k": 2} if method == "looksam" else {}))
    before = [p.detach().clone() for p in tiny_mlp.parameters()]
    for _ in range(5):                                  # momentum builds up for MSAM after step 1
        for idx, x, y in train_loader:
            m.step(x, y, nn.CrossEntropyLoss(), idx)
    assert all(torch.equal(a, b) for a, b in zip(before, tiny_mlp.parameters()))


# -- unknown hyperparameters are errors --------------------------------------------------------------
def test_unknown_optimizer_hyperparameter_is_an_error():
    p = [nn.Parameter(torch.randn(3, 3))]
    with pytest.raises(ValueError, match="does not take hyperparameter.*momentum.*it takes: lr"):
        build_optimizer("adamw", p, lr=0.01, momentum=0.9)
    with pytest.raises(KeyError):
        O.check_hparams("lion", {})


def test_unknown_method_hyperparameter_is_an_error(tiny_mlp):
    opt = build_optimizer("adamw", tiny_mlp.parameters())
    with pytest.raises(ValueError, match="'erm' does not take.*rho.*it takes: none"):
        S.build_method("erm", tiny_mlp, opt, num_classes=4, num_train=8, rho=0.05)
    with pytest.raises(ValueError, match="kl_start"):
        S.check_hparams("mesa", {"kl_start": 1})        # misspelt kl_start_epoch
    assert S.method_hparams("asam") == ["rho", "adaptive"]


def test_adaptive_true_on_sam_gives_the_asam_step(synth):
    from optframework.models import build_model

    train_loader, _, _ = synth
    idx, x, y = next(iter(train_loader))
    outs = []
    for name, hp in (("sam", {"rho": 0.5, "adaptive": True}), ("asam", {"rho": 0.5})):
        torch.manual_seed(0)
        model = build_model("mlp", 3, 4, 8)
        opt = build_optimizer("sgd", model.parameters(), lr=0.1, momentum=0.0)
        m = S.build_method(name, model, opt, num_classes=4, num_train=128,
                           device=torch.device("cpu"), **hp)
        m.step(x, y, nn.CrossEntropyLoss(), idx)
        outs.append([p.detach().clone() for p in model.parameters()])
        assert m.effective_hparams()["adaptive"] is True
    assert all(torch.equal(a, b) for a, b in zip(*outs))


def test_saf_without_dataset_sizes_is_a_value_error(tiny_mlp):
    opt = build_optimizer("adamw", tiny_mlp.parameters())
    with pytest.raises(ValueError, match="num_train and num_classes"):
        S.SAF(tiny_mlp, opt)


# -- the KL hybrids' AdamW fallback ---------------------------------------------------------------
class _Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(6, 5)                          # weight -> KL, bias -> fallback


@pytest.mark.requires_kl
def test_kl_fallback_keeps_adamw_betas_unless_betas_are_set():
    m = _Mixed()
    opt = build_optimizer("kl-soap", m.parameters(), lr=1e-3)
    assert [g["betas"] for g in opt.param_groups] == [(0.9, 0.98), (0.9, 0.999)]
    opt = build_optimizer("kl-soap", m.parameters(), lr=1e-3, betas=[0.8, 0.95])
    assert [tuple(g["betas"]) for g in opt.param_groups] == [(0.8, 0.95), (0.8, 0.95)]


@pytest.mark.requires_kl
def test_index_records_the_kl_fallback(tmp_path):
    run_experiment(_cfg(tmp_path, optimizer="kl-shampoo", epochs=1,
                        optimizer_hparams={"lr": 1e-3}))
    with open(os.path.join(str(tmp_path), "index.jsonl")) as f:
        row = json.loads(f.readline())
    assert row["fallback.betas"] == [0.9, 0.999] and row["optimizer.betas"] == [0.9, 0.98]


# -- the checksum gate in front of _kl.py and fetch_kl's upgrade path -----------------------------
KL_PATH = os.path.join(os.path.dirname(fetch_kl.__file__), "_kl.py")


@pytest.mark.requires_kl
def test_fetch_kl_upgrades_the_published_file_offline(tmp_path):
    current = open(KL_PATH, "rb").read().replace(b"\r\n", b"\n").decode()
    assert hashlib.sha256(current.encode()).hexdigest() == fetch_kl.RESULT_SHA256
    v1 = fetch_kl.HEADER_V1 + current[len(fetch_kl.HEADER):].replace(fetch_kl.GUARD,
                                                                     fetch_kl.GUARD_V1)
    assert hashlib.sha256(v1.encode()).hexdigest() == fetch_kl.RESULT_SHA256_V1
    dest = tmp_path / "_kl.py"
    dest.write_text(v1)
    assert fetch_kl.fetch(dest=str(dest)) == 0                   # no network needed
    assert dest.read_text() == current
    assert not os.path.exists(str(dest) + ".tmp")


def test_fetch_kl_refuses_a_modified_file_and_bad_downloads(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "_kl.py"
    dest.write_text("# edited\n")
    assert fetch_kl.fetch(dest=str(dest)) == 1
    assert dest.read_text() == "# edited\n"                     # never overwritten silently

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(b"tampered"))
    assert fetch_kl.fetch(dest=str(tmp_path / "new.py"), force=True) == 1
    assert not os.path.exists(tmp_path / "new.py")
    assert "checksum mismatch" in capsys.readouterr().err


def test_upgrade_refuses_text_that_is_not_the_first_result():
    with pytest.raises(ValueError):
        fetch_kl.upgrade("print('hello')\n")


@pytest.mark.requires_kl
def test_kl_import_verifies_the_checksum(monkeypatch):
    p = [nn.Parameter(torch.randn(4, 3))]
    monkeypatch.setattr(fetch_kl, "RESULT_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="does not match the checksum"):
        build_optimizer("kl-soap", p, lr=0.01)
    current = hashlib.sha256(open(KL_PATH, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    monkeypatch.setattr(fetch_kl, "RESULT_SHA256_V1", current)  # pretend it is the old file
    with pytest.warns(UserWarning, match="earlier fetch_kl result"):
        build_optimizer("kl-soap", p, lr=0.01)


def test_fetch_kl_imports_without_torch():
    import subprocess
    import sys

    code = ("import sys; sys.modules['torch'] = None; "
            "import importlib.util as u; s = u.spec_from_file_location('f', %r); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); print(m.RESULT_SHA256)"
            % fetch_kl.__file__)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == fetch_kl.RESULT_SHA256


# -- HybridOptimizer --------------------------------------------------------------------------------
def test_hybrid_closure_runs_with_gradients_enabled():
    w = nn.Parameter(torch.ones(2))
    h = HybridOptimizer([torch.optim.SGD([w], lr=0.1)])

    def closure():
        h.zero_grad()
        loss = (w ** 2).sum()
        loss.backward()                                         # fails under no_grad
        return loss

    assert float(h.step(closure).detach()) == pytest.approx(2.0)
    assert torch.allclose(w.detach(), torch.full((2,), 0.8))
    with pytest.raises(ValueError):
        h.load_state_dict({"optimizers": []})


# -- evaluation loss and the float32 language-model loss ------------------------------------------
def test_evaluation_uses_the_plain_cross_entropy(tmp_path):
    tr = Trainer(_cfg(tmp_path, label_smoothing=0.2, epochs=1))
    loss, _ = tr._evaluate(tr.val_loader)
    tr.model.eval()
    with torch.no_grad():
        ref = [nn.CrossEntropyLoss(reduction="sum")(tr.model(x), y).item()
               for _, x, y in tr.val_loader]
    n = sum(len(y) for _, _, y in tr.val_loader)
    assert loss == pytest.approx(sum(ref) / n, rel=1e-6)


def test_fp32_lm_loss_casts_bfloat16_logits():
    logits = torch.randn(6, 11).to(torch.bfloat16)
    y = torch.randint(0, 11, (2, 3))
    assert _LMLoss()(logits, y).dtype == torch.bfloat16
    assert _LMLoss(fp32=True)(logits, y).dtype == torch.float32
    s = S._kl_trajectory(logits, logits + 0.01, 5.0, dtype=torch.float32)
    assert s.dtype == torch.float32


def test_fp32_lm_loss_reaches_the_method_and_the_record(tmp_path):
    tr = Trainer(_cfg(tmp_path, sam="mesa", fp32_lm_loss=True, epochs=1))
    assert tr.method.kl_dtype == torch.float32
    assert Trainer(_cfg(tmp_path, sam="mesa", epochs=1)).method.kl_dtype is None


# -- device checks, deterministic mode and a warning-free sharpness probe ----------------------------
@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a host without CUDA")
def test_cuda_without_cuda_is_an_error():
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        _resolve_device("cuda")


def test_deterministic_mode_sets_the_flags(tmp_path):
    try:
        Trainer(_cfg(tmp_path, deterministic=True, epochs=1))
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False


def test_sharpness_probe_raises_no_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_experiment(_cfg(tmp_path, log_sharpness=True, epochs=1))


# -- a method that counts no passes is not recorded as free ------------------------------------------
class _Uncounted(S.SharpnessMethod):
    def step(self, x, y, loss_fn, idx=None):
        self.opt.zero_grad()
        logits = self.model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        self.opt.step()
        return loss.item(), logits.detach()


class _Counted(_Uncounted):
    def step(self, x, y, loss_fn, idx=None):
        out = super().step(x, y, loss_fn, idx)
        self._count_passes(1, 1, x.shape[0])
        return out


def test_a_method_that_counts_no_passes_warns_and_records_no_flops(tmp_path, monkeypatch):
    monkeypatch.setitem(S.SAM_METHODS, "uncounted", _Uncounted)
    monkeypatch.setitem(S.SAM_METHODS, "counted", _Counted)
    with pytest.warns(UserWarning, match="counted no passes"):
        s = run_experiment(_cfg(tmp_path / "u", sam="uncounted", epochs=1))["summary"]
    assert "forward_passes" not in s and "total_train_flops" not in s
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = run_experiment(_cfg(tmp_path / "c", sam="counted", epochs=1))["summary"]
    assert s["forward_passes_per_step"] == 1.0 and s["total_train_flops"] > 0


def test_val_fraction_zero_warns_on_a_real_dataset(tmp_path, monkeypatch, capsys):
    import optframework.train as T
    from optframework.data import DatasetSpec, build_dataloaders

    def fake(name, **kw):
        tr, va, te, _ = build_dataloaders("synthetic", **kw)
        return tr, te, te, DatasetSpec("cifar10", 3, 4, 8)

    monkeypatch.setattr(T, "build_dataloaders", fake)
    T.Trainer(_cfg(tmp_path, dataset="cifar10", val_fraction=0.0, epochs=1))
    assert "selected on the cifar10 test split" in capsys.readouterr().out
    T.Trainer(_cfg(tmp_path, dataset="cifar10", val_fraction=0.1, epochs=1))
    assert "test split" not in capsys.readouterr().out


# -- language-model records and the empty-loader guard ---------------------------------------------
def _lm_cfg(out_dir, **kw):
    base = dict(sam="erm", optimizer="adamw", model="gpt2-test", dataset="lm-synthetic", seed=0,
                epochs=1, batch_size=4, val_batch_size=8, device="cpu", num_workers=0,
                augment=False, out_dir=str(out_dir), data_root=str(out_dir), val_fraction=0.0,
                block_size=16, max_train_blocks=8, max_eval_blocks=4, pretrained=False,
                optimizer_hparams={"lr": 1e-3})
    base.update(kw)
    return ExperimentConfig(**base)


def test_lm_history_counts_sequences_and_tokens(tmp_path):
    pytest.importorskip("transformers")
    row = run_experiment(_lm_cfg(tmp_path))["history"][0]
    assert row["tokens_per_sec"] == pytest.approx(row["samples_per_sec"] * 16, rel=1e-6)


def test_empty_language_training_split_is_a_clear_error(tmp_path):
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="yields no batch"):
        Trainer(_lm_cfg(tmp_path, max_train_blocks=3, batch_size=4))


def test_peak_rss_is_recorded_on_posix(tmp_path):
    import sys

    from optframework.hardware import resource_usage

    if sys.platform.startswith("win"):
        pytest.skip("Windows records peak_wset through psutil")
    assert resource_usage(torch.device("cpu"))["process_peak_rss_gb"] > 0


def test_hybrid_forwards_groups_grads_and_state():
    """The hybrid exposes its sub-optimizers' groups live, clears every gradient, and its
    state round-trips into a fresh hybrid that then steps identically."""
    import copy

    from optframework.optimizers import set_lr

    torch.manual_seed(0)
    a, b = nn.Parameter(torch.randn(4, 3)), nn.Parameter(torch.randn(5))
    h = HybridOptimizer([torch.optim.Adam([a], lr=0.1), torch.optim.SGD([b], lr=0.2, momentum=0.9)])
    set_lr(h, 0.05)
    assert [o.param_groups[0]["lr"] for o in h.optimizers] == [0.05, 0.05]

    def step(opt, x, y):
        opt.zero_grad()
        ((x ** 2).sum() + (y ** 3).sum()).backward()
        opt.step()

    step(h, a, b)
    a2, b2 = copy.deepcopy(a), copy.deepcopy(b)
    h2 = HybridOptimizer([torch.optim.Adam([a2], lr=0.05), torch.optim.SGD([b2], lr=0.05, momentum=0.9)])
    h2.load_state_dict(copy.deepcopy(h.state_dict()))
    step(h, a, b)
    step(h2, a2, b2)
    assert torch.equal(a, a2) and torch.equal(b, b2)
    h.zero_grad()
    assert a.grad is None and b.grad is None
