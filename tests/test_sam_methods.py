"""Tests for the unified SharpnessMethod interface and every SAM variant.

Each method is a thin wrapper around a base optimizer exposing
``step(x, y, loss_fn, idx) -> (loss_value, logits)``.
"""
import copy

import pytest
import torch
import torch.nn as nn

from optframework.models import build_model
from optframework.optimizers import build_optimizer
from optframework.sam import build_method, list_methods

METHODS = ["erm", "sam", "asam", "looksam", "msam", "saf", "mesa"]
CE = nn.CrossEntropyLoss()


def _make(method, model, opt="sgd", lr=0.1, num_classes=4, num_train=128, **hp):
    base = build_optimizer(opt, model.parameters(), lr=lr)
    return build_method(method, model, base, num_classes=num_classes,
                        num_train=num_train, device=torch.device("cpu"), **hp)


def _one_batch(synth):
    train, _, spec = synth
    idx, x, y = next(iter(train))
    return idx, x, y, spec


@pytest.mark.parametrize("method", METHODS)
def test_step_returns_loss_and_logits(method, synth):
    idx, x, y, spec = _one_batch(synth)
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make(method, model, num_classes=spec.num_classes)
    loss, logits = m.step(x, y, CE, idx)
    assert isinstance(loss, float)
    assert logits.shape == (x.shape[0], spec.num_classes)
    assert torch.isfinite(torch.tensor(loss))


@pytest.mark.parametrize("method", METHODS)
def test_zero_lr_leaves_params_unchanged(method, synth):
    """With a zero learning-rate base optimizer, every perturb/restore must net to identity."""
    idx, x, y, spec = _one_batch(synth)
    model = build_model("mlp", 3, spec.num_classes, 8)
    before = [p.detach().clone() for p in model.parameters()]
    m = _make(method, model, opt="sgd", lr=0.0, num_classes=spec.num_classes)
    for _ in range(3):
        m.step(x, y, CE, idx)
    for b, p in zip(before, model.parameters()):
        assert torch.equal(b, p)                       # bit for bit: perturbations are restored


@pytest.mark.parametrize("method", METHODS)
def test_method_learns(method, synth):
    """Each method should fit the separable synthetic task to high train accuracy."""
    train, _, spec = synth
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make(method, model, opt="adamw", lr=0.05, num_classes=spec.num_classes)
    losses = []
    for epoch in range(12):
        m.set_epoch(epoch)
        for idx, x, y in train:
            losses.append(m.step(x, y, CE, idx)[0])
    # measure train accuracy (every method reaches 100% here; the margin absorbs platform noise)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for idx, x, y in train:
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    assert correct / total >= 0.95
    assert sum(losses[-4:]) / 4 < 0.5 * sum(losses[:4]) / 4      # the loss falls well below its start


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("opt", ["adamw", "soap", "kl-soap"])
def test_composes_with_optimizers(method, opt, synth):
    """Any SAM method must compose with any base optimizer without error."""
    idx, x, y, spec = _one_batch(synth)
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make(method, model, opt=opt, lr=0.01, num_classes=spec.num_classes)
    for _ in range(4):
        loss, _ = m.step(x, y, CE, idx)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_requires_index_flags():
    model = build_model("mlp", 3, 4, 8)
    assert _make("saf", model).requires_index is True
    for method in ["erm", "sam", "asam", "looksam", "msam", "mesa"]:
        model = build_model("mlp", 3, 4, 8)
        assert _make(method, model).requires_index is False


def test_erm_matches_manual_training(synth):
    """ERM must be exactly equivalent to a plain forward/backward/step loop."""
    train, _, spec = synth
    m1 = build_model("mlp", 3, spec.num_classes, 8)
    m2 = copy.deepcopy(m1)
    o1 = build_optimizer("sgd", m1.parameters(), lr=0.1)
    o2 = build_optimizer("sgd", m2.parameters(), lr=0.1)
    method = build_method("erm", m1, o1, num_classes=spec.num_classes)
    for i, (idx, x, y) in enumerate(train):
        method.step(x, y, CE, idx)
        o2.zero_grad()
        CE(m2(x), y).backward()
        o2.step()
        if i >= 3:
            break
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_sam_diverges_from_erm(synth):
    """SAM's ascent step must produce a different trajectory than plain ERM."""
    train, _, spec = synth
    m1 = build_model("mlp", 3, spec.num_classes, 8)
    m2 = copy.deepcopy(m1)
    erm = build_method("erm", m1, build_optimizer("sgd", m1.parameters(), lr=0.1),
                       num_classes=spec.num_classes)
    sam = build_method("sam", m2, build_optimizer("sgd", m2.parameters(), lr=0.1),
                       num_classes=spec.num_classes, rho=0.1)
    for i, (idx, x, y) in enumerate(train):
        erm.step(x, y, CE, idx)
        sam.step(x, y, CE, idx)
        if i >= 3:
            break
    diff = sum((a - b).abs().sum().item() for a, b in zip(m1.parameters(), m2.parameters()))
    assert diff > 1e-6


def test_asam_differs_from_sam(synth):
    train, _, spec = synth
    m1 = build_model("mlp", 3, spec.num_classes, 8)
    m2 = copy.deepcopy(m1)
    sam = build_method("sam", m1, build_optimizer("sgd", m1.parameters(), lr=0.1),
                       num_classes=spec.num_classes, rho=0.5)
    asam = build_method("asam", m2, build_optimizer("sgd", m2.parameters(), lr=0.1),
                        num_classes=spec.num_classes, rho=0.5)
    for i, (idx, x, y) in enumerate(train):
        sam.step(x, y, CE, idx)
        asam.step(x, y, CE, idx)
        if i >= 3:
            break
    diff = sum((a - b).abs().sum().item() for a, b in zip(m1.parameters(), m2.parameters()))
    assert diff > 1e-6


def test_mesa_maintains_ema(synth):
    idx, x, y, spec = _one_batch(synth)
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make("mesa", model, opt="sgd", lr=0.2, num_classes=spec.num_classes)
    assert isinstance(m.ema_model, nn.Module)
    for epoch in range(3):
        m.set_epoch(epoch)
        m.step(x, y, CE, idx)
    # EMA lags the trained model, so at least one parameter must differ.
    diff = sum((a - b).abs().sum().item()
               for a, b in zip(model.parameters(), m.ema_model.parameters()))
    assert diff > 0.0
    assert all(torch.isfinite(p).all() for p in m.ema_model.parameters())


def test_mesa_ema_smooths_batchnorm_buffers(synth):
    """MESA's teacher is timm's ModelEmaV2, which EMAs *all* state including BatchNorm running
    stats. So on a model with BatchNorm the teacher's running stats must lag (differ from) the
    student's current stats -- a plain copy (the earlier behaviour) would make them identical."""
    train, _, spec = synth
    model = build_model("cnn", 3, spec.num_classes, 8)  # TinyCNN has BatchNorm
    m = _make("mesa", model, opt="sgd", lr=0.1, num_classes=spec.num_classes, ema_decay=0.9)
    for epoch in range(2):
        m.set_epoch(epoch)
        for idx, x, y in train:
            m.step(x, y, CE, idx)
    float_bufs = [(e, b) for e, b in zip(m.ema_model.buffers(), model.buffers())
                  if e.dtype.is_floating_point]
    assert float_bufs  # the CNN has BN running_mean / running_var
    assert any(not torch.allclose(e, b) for e, b in float_bufs)  # lagged -> EMA, not a copy


def test_saf_writes_trajectory_memory(synth):
    train, _, spec = synth
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make("saf", model, opt="sgd", lr=0.1, num_classes=spec.num_classes,
              num_train=len(train.dataset))
    assert m.memory.shape[0] == len(train.dataset)
    assert m.memory.shape[-1] == spec.num_classes
    m.set_epoch(0)
    idx, x, y = next(iter(train))
    m.step(x, y, CE, idx)
    # the rows corresponding to this batch must have been written
    assert m.memory[idx].abs().sum().item() > 0.0


def test_saf_kl_gated_until_lookback_recorded(synth):
    """SAF must not apply its KL term before `lookback` epochs are recorded -- otherwise it would
    read an unwritten, all-zeros trajectory slot. With lookback=2, epochs 0-1 must be identical
    to plain ERM; the KL term may only start once two epochs of logits exist."""
    train, _, spec = synth
    m_saf = build_model("mlp", 3, spec.num_classes, 8)
    m_erm = copy.deepcopy(m_saf)
    saf = build_method("saf", m_saf, build_optimizer("sgd", m_saf.parameters(), lr=0.1),
                       num_classes=spec.num_classes, num_train=len(train.dataset),
                       lookback=2, kl_start_epoch=0)
    erm = build_method("erm", m_erm, build_optimizer("sgd", m_erm.parameters(), lr=0.1),
                       num_classes=spec.num_classes)
    assert saf.kl_start == 2  # max(kl_start_epoch=0, lookback=2): never start before lookback
    for epoch in range(2):  # epochs 0 and 1: KL off, so SAF must equal ERM step for step
        saf.set_epoch(epoch)
        erm.set_epoch(epoch)
        for idx, x, y in train:
            saf.step(x, y, CE, idx)
            erm.step(x, y, CE, idx)
    for a, b in zip(m_saf.parameters(), m_erm.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_looksam_periodic_second_pass(synth):
    """LookSAM only does the expensive ascent every k steps; it must still run for k>1."""
    train, _, spec = synth
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make("looksam", model, opt="sgd", lr=0.1, num_classes=spec.num_classes, k=3)
    for i, (idx, x, y) in enumerate(train):
        loss, _ = m.step(x, y, CE, idx)
        assert torch.isfinite(torch.tensor(loss))
        if i >= 6:
            break


def test_msam_perturbs_along_negative_momentum(synth):
    """MSAM must evaluate its gradient at the official look-ahead point ``w - rho*v/||v||``. The
    momentum buffer accumulates ``+grad`` (uphill), so this is a *lower*-loss point -- matching
    github.com/MarlonBecker/MSAM (verified directly against its own move_back_from_momentumAscent),
    which is a Nesterov-like look-ahead, not a SAM-style ascent. Regression guard against flipping
    the perturbation sign. With the base lr at 0, step() leaves the weights unchanged, so the loss
    MSAM returns is the loss at its own perturbed point, comparable to the clean loss at w."""
    from optframework.optimizers import set_lr

    train, _, spec = synth
    model = build_model("mlp", 3, spec.num_classes, 8)
    m = _make("msam", model, opt="sgd", lr=0.1, num_classes=spec.num_classes, rho=0.3)
    for epoch in range(3):  # build a non-trivial momentum buffer
        m.set_epoch(epoch)
        for idx, x, y in train:
            m.step(x, y, CE, idx)
    set_lr(m.opt, 0.0)  # freeze weights: a step is now just perturb -> evaluate -> restore
    idx, x, y = next(iter(train))
    with torch.no_grad():
        clean = CE(model(x), y).item()
    perturbed, _ = m.step(x, y, CE, idx)
    assert perturbed < clean  # official momentum look-ahead direction, not SAM-style ascent


def test_effective_hparams_capture_defaults():
    """Each method must report its resolved hyperparameters -- including ones left at default --
    so the logs fully document the configuration even when the user set nothing."""
    assert _make("erm", build_model("mlp", 3, 4, 8)).effective_hparams() == {}
    assert _make("sam", build_model("mlp", 3, 4, 8)).effective_hparams() == {"rho": 0.05, "adaptive": False}
    assert _make("asam", build_model("mlp", 3, 4, 8)).effective_hparams() == {"rho": 0.5, "adaptive": True}
    assert set(_make("looksam", build_model("mlp", 3, 4, 8)).effective_hparams()) == {"rho", "alpha", "k"}
    assert set(_make("msam", build_model("mlp", 3, 4, 8)).effective_hparams()) == {"rho", "momentum"}
    assert set(_make("saf", build_model("mlp", 3, 4, 8)).effective_hparams()) == {
        "reinforce", "temperature", "lookback", "kl_start_epoch"}
    assert set(_make("mesa", build_model("mlp", 3, 4, 8)).effective_hparams()) == {
        "reinforce", "temperature", "ema_decay", "kl_start_epoch"}


def test_pass_counters_match_method_cost(synth):
    """Each method must accurately count the forward/backward passes it performs -- the empirical
    cost the framework reports against ERM's 1F/1B."""
    idx, x, y, spec = _one_batch(synth)
    B = x.shape[0]
    for name, (f, b) in {"erm": (1, 1), "sam": (2, 2), "asam": (2, 2),
                         "msam": (1, 1), "saf": (1, 1)}.items():
        m = _make(name, build_model("mlp", 3, spec.num_classes, 8), num_classes=spec.num_classes)
        m.set_epoch(0)
        m.step(x, y, CE, idx)
        assert (m.n_forward, m.n_backward) == (f, b), name
        assert (m.forward_samples, m.backward_samples) == (f * B, b * B), name
    # MESA does 2 forwards (student + EMA teacher) and 1 backward once its KL term is active.
    m = _make("mesa", build_model("mlp", 3, spec.num_classes, 8), num_classes=spec.num_classes)
    m.set_epoch(0)
    m.step(x, y, CE, idx)
    assert (m.n_forward, m.n_backward) == (2, 1)


def test_looksam_pass_count_follows_k_schedule(synth):
    """LookSAM does 2F/2B on each periodic ascent step (t % k == 0) and 1F/1B on reuse steps."""
    train, _, spec = synth
    k = 3
    m = _make("looksam", build_model("mlp", 3, spec.num_classes, 8),
              num_classes=spec.num_classes, k=k)
    steps = 0
    for idx, x, y in train:
        m.step(x, y, CE, idx)
        steps += 1
    expected = sum(2 if t % k == 0 else 1 for t in range(steps))
    assert m.n_forward == expected and m.n_backward == expected


def test_looksam_matches_algorithm_1(synth):
    """LookSAM must hand its base optimizer exactly what Algorithm 1 of Liu et al. (2022,
    arXiv:2203.02714) prescribes. A from-scratch flat-vector transcription of the algorithm runs
    beside it in float64, reading the weights before every step: on an ascent step (t % k == 0,
    the first step included) the base optimizer must receive the perturbed gradient g_s at
    w + rho*g/||g||; on a reuse step g + alpha*||g||*g_v/||g_v||, where g_v, the part of g_s
    orthogonal to g, is the direction stored at the last ascent. With k=1 LookSAM must be SAM."""
    from torch.func import functional_call

    class Recorder(torch.optim.SGD):
        """Plain SGD that keeps a flat copy of the gradient it is handed at every step."""

        def __init__(self, params, lr):
            super().__init__(params, lr=lr)
            self.handed = []

        def step(self, closure=None):
            self.handed.append(torch.cat([p.grad.reshape(-1) for group in self.param_groups
                                          for p in group["params"]]))
            return super().step(closure)

    torch.manual_seed(0)
    train, _, spec = synth
    batches = [(x.double(), y) for _, x, y in train]
    rho, alpha, k = 0.1, 0.7, 3
    model = build_model("mlp", 3, spec.num_classes, 8).double()
    names, params = zip(*model.named_parameters())

    def grad_at(w, x, y):
        """Minibatch-loss gradient at the flat weights w (the model's own weights are untouched)."""
        w = w.detach().requires_grad_(True)
        pieces = torch.split(w, [p.numel() for p in params])
        weights = {n: v.view_as(p) for n, v, p in zip(names, pieces, params)}
        return torch.autograd.grad(CE(functional_call(model, weights, (x,)), y), w)[0]

    opt = Recorder(model.parameters(), lr=0.05)
    m = build_method("looksam", model, opt, num_classes=spec.num_classes, rho=rho, alpha=alpha, k=k)
    for t in range(3 * k):
        x, y = batches[t % len(batches)]
        w = torch.cat([p.detach().reshape(-1) for p in params])
        g = grad_at(w, x, y)
        if t % k == 0:  # SAM step: epsilon = rho*g/||g||, g_s at w + epsilon, g_v from g_s
            gs = grad_at(w + rho * g / g.norm(), x, y)
            cos = g.dot(gs) / (g.norm() * gs.norm())
            gv = gs - gs.norm() * cos * g / g.norm()
            want = gs
        else:           # reuse step: g + alpha * ||g||/||g_v|| * g_v
            want = g + alpha * g.norm() / gv.norm() * gv
        m.step(x, y, CE)
        assert (opt.handed[-1] - want).norm() <= 1e-8 * want.norm(), f"step {t}"
        if t % k == 0:  # the stored direction is orthogonal to the clean gradient
            stored = torch.cat([m.gv[p].reshape(-1) for p in params])
            assert stored.dot(g).abs() <= 1e-8 * stored.norm() * g.norm(), f"step {t}"
    # k=1 makes every step a SAM step ("LookSAM-1 is the same as the original SAM").
    m1 = build_model("mlp", 3, spec.num_classes, 8).double()
    m2 = copy.deepcopy(m1)
    look1 = build_method("looksam", m1, torch.optim.SGD(m1.parameters(), lr=0.05),
                         num_classes=spec.num_classes, rho=rho, alpha=alpha, k=1)
    sam = build_method("sam", m2, torch.optim.SGD(m2.parameters(), lr=0.05),
                       num_classes=spec.num_classes, rho=rho)
    for x, y in batches:
        look1.step(x, y, CE)
        sam.step(x, y, CE)
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-15)


def test_set_epoch_updates_state():
    model = build_model("mlp", 3, 4, 8)
    m = _make("saf", model)
    m.set_epoch(5)
    assert m.epoch == 5


def test_list_methods_complete():
    assert set(list_methods()) == set(METHODS)
