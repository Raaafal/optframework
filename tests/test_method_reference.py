"""Numerical reference tests: every sharpness method's step against a hand computation of its
update rule on a tiny linear model, with plain SGD (lr=eta, no momentum, no weight decay) as the
base optimizer, so ``w_new = w - eta * g_used``. A swapped KL direction, a wrong memory slot, a
missing normalisation or a perturbation of the wrong sign fails these."""
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from optframework.optimizers import build_optimizer
from optframework.sam import build_method

ETA = 0.1
CE = nn.CrossEntropyLoss()


def _setup(seed=0, n=6, d=5, k=3):
    torch.manual_seed(seed)
    model = nn.Linear(d, k)
    x = torch.randn(n, d)
    y = torch.randint(0, k, (n,))
    idx = torch.arange(n)
    return model, x, y, idx


def _grads(model, loss):
    return torch.autograd.grad(loss, list(model.parameters()))


def _method(name, model, **hp):
    opt = build_optimizer("sgd", model.parameters(), lr=ETA, momentum=0.0)
    return build_method(name, model, opt, num_classes=3, num_train=6, device=torch.device("cpu"),
                        **hp)


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _close(a, b, tol=1e-6):
    return all(torch.allclose(u, v, atol=tol, rtol=0) for u, v in zip(a, b))


def _at(model, ws):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p, w in zip(m.parameters(), ws):
            p.copy_(w)
    return m


@pytest.mark.parametrize("name, adaptive, rho", [("sam", False, 0.05), ("asam", True, 0.5)])
def test_sam_and_asam_step(name, adaptive, rho):
    model, x, y, idx = _setup()
    w = _params(model)
    g = _grads(model, CE(model(x), y))
    if adaptive:
        norm = torch.sqrt(sum(((wi.abs() * gi) ** 2).sum() for wi, gi in zip(w, g)))
        e = [rho * wi ** 2 * gi / (norm + 1e-12) for wi, gi in zip(w, g)]
    else:
        norm = torch.sqrt(sum((gi ** 2).sum() for gi in g))
        e = [rho * gi / (norm + 1e-12) for gi in g]
    pert = _at(model, [wi + ei for wi, ei in zip(w, e)])
    g_adv = _grads(pert, CE(pert(x), y))
    expected = [wi - ETA * gi for wi, gi in zip(w, g_adv)]
    _method(name, model, rho=rho).step(x, y, CE, idx)
    assert _close(_params(model), expected)


def test_looksam_reuses_the_orthogonal_direction():
    model, x, y, idx = _setup()
    rho, alpha = 0.1, 0.7
    w = _params(model)
    # step 0 (t % k == 0): a SAM step, storing the normalised orthogonal part of g_adv
    g = _grads(model, CE(model(x), y))
    norm = torch.sqrt(sum((gi ** 2).sum() for gi in g))
    pert = _at(model, [wi + rho * gi / (norm + 1e-12) for wi, gi in zip(w, g)])
    g_adv = _grads(pert, CE(pert(x), y))
    coef = sum((a * b).sum() for a, b in zip(g_adv, g)) / (sum((b ** 2).sum() for b in g) + 1e-12)
    gv = [a - coef * b for a, b in zip(g_adv, g)]
    gv_norm = torch.sqrt(sum((v ** 2).sum() for v in gv)) + 1e-12
    gv = [v / gv_norm for v in gv]
    w1 = [wi - ETA * gi for wi, gi in zip(w, g_adv)]
    # step 1 (reuse): g + alpha * ||g|| * gv
    m1 = _at(model, w1)
    g1 = _grads(m1, CE(m1(x), y))
    n1 = torch.sqrt(sum((gi ** 2).sum() for gi in g1))
    w2 = [wi - ETA * (gi + alpha * n1 * v) for wi, gi, v in zip(w1, g1, gv)]
    m = _method("looksam", model, rho=rho, alpha=alpha, k=2)
    m.step(x, y, CE, idx)
    m.step(x, y, CE, idx)
    assert _close(_params(model), w2, tol=1e-5)


def test_msam_looks_ahead_against_the_momentum():
    model, x, y, idx = _setup()
    rho, mom = 0.3, 0.9
    w = _params(model)
    # step 0: the momentum buffer is zero, so no perturbation; v <- g
    g0 = _grads(model, CE(model(x), y))
    w1 = [wi - ETA * gi for wi, gi in zip(w, g0)]
    v = list(g0)
    # step 1: gradient at w - rho * v/||v||, applied at w; v <- mom * v + g
    vn = torch.sqrt(sum((vi ** 2).sum() for vi in v))
    look = _at(model, [wi - rho * vi / (vn + 1e-12) for wi, vi in zip(w1, v)])
    g1 = _grads(look, CE(look(x), y))
    w2 = [wi - ETA * gi for wi, gi in zip(w1, g1)]
    m = _method("msam", model, rho=rho, momentum=mom)
    m.step(x, y, CE, idx)
    m.step(x, y, CE, idx)
    assert _close(_params(model), w2)
    assert _close(m.v, [mom * a + b for a, b in zip(v, g1)])


def _kl_teacher_student(student, teacher, t):
    """KL(softmax(teacher/T) || softmax(student/T)) * T^2, written out."""
    p = F.softmax(teacher / t, dim=1)
    return (p * (torch.log(p) - F.log_softmax(student / t, dim=1))).sum(1).mean() * t ** 2


def test_saf_reads_the_lookback_slot_and_uses_kl_teacher_to_student():
    model, x, y, idx = _setup()
    reinforce, t, lookback = 0.5, 2.0, 1
    m = _method("saf", model, reinforce=reinforce, temperature=t, lookback=lookback,
                kl_start_epoch=1)
    m.set_epoch(0)
    with torch.no_grad():
        logits0 = model(x)
    m.step(x, y, CE, idx)                                # epoch 0: CE only, logits stored
    stored = m.memory[idx, 0].clone()
    assert torch.allclose(stored, logits0)               # the outputs before this step's update
    w = _params(model)
    # epoch 1: KL to the outputs recorded `lookback` epochs ago (slot (1 - 1) % 2 = 0)
    m.set_epoch(1)
    loss = CE(model(x), y) + reinforce * _kl_teacher_student(model(x), stored, t)
    g = _grads(model, loss)
    expected = [wi - ETA * gi for wi, gi in zip(w, g)]
    m.step(x, y, CE, idx)
    assert _close(_params(model), expected)
    assert m.memory[idx, 1].abs().sum() > 0               # epoch 1 wrote slot 1, not slot 0
    assert torch.equal(m.memory[idx, 0], stored)


def test_mesa_uses_kl_teacher_to_student_and_updates_the_ema():
    model, x, y, idx = _setup()
    reinforce, t, decay = 0.4, 5.0, 0.9
    m = _method("mesa", model, reinforce=reinforce, temperature=t, ema_decay=decay,
                kl_start_epoch=0)
    w = _params(model)
    assert _close(_params(m.ema_model), w)                 # the teacher starts as a copy
    # Give the teacher the lag an EMA has after some steps: with identical student and teacher the
    # KL and its gradient vanish in both directions, and the direction would go untested.
    with torch.no_grad():
        for p in m.ema_model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    teacher = _params(m.ema_model)
    with torch.no_grad():
        t_logits = m.ema_model(x)
    loss = CE(model(x), y) + reinforce * _kl_teacher_student(model(x), t_logits, t)
    g = _grads(model, loss)
    expected = [wi - ETA * gi for wi, gi in zip(w, g)]
    m.step(x, y, CE, idx)
    assert _close(_params(model), expected)
    assert _close(_params(m.ema_model),
                  [decay * ti + (1 - decay) * wi for ti, wi in zip(teacher, expected)])


def test_kl_direction_differs_from_its_reverse():
    """Guard for the tests above: the two KL directions give different gradients here, so a
    swapped implementation cannot pass them."""
    torch.manual_seed(1)
    s = torch.randn(4, 3, requires_grad=True)
    tch = torch.randn(4, 3)
    a = torch.autograd.grad(_kl_teacher_student(s, tch, 2.0), s)[0]
    p = F.softmax(s / 2.0, dim=1)
    rev = (p * (torch.log(p) - F.log_softmax(tch / 2.0, dim=1))).sum(1).mean() * 4.0
    b = torch.autograd.grad(rev, s)[0]
    assert not torch.allclose(a, b, atol=1e-4)
