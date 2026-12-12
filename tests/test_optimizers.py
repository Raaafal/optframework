"""Tests for the optimizer registry and the vendored second-order optimizers.

Note: SOAP and the KL optimizers deliberately skip their very first step (the first
gradient is only used to seed the preconditioner), so tests run several steps.
"""
import pytest
import torch
import torch.nn as nn

from optframework.optimizers import build_optimizer, OPTIMIZERS

ALL_OPT = ["adamw", "sgd", "soap", "kl-soap", "kl-shampoo"]
# Per-optimizer learning rates that comfortably converge on the tiny regression below.
LR = {"adamw": 0.05, "sgd": 0.1, "soap": 0.05, "kl-soap": 0.05, "kl-shampoo": 0.05}


def _regression():
    torch.manual_seed(0)
    model = nn.Linear(6, 4)  # 2D weight (KL-eligible) + 1D bias (routed to AdamW)
    X = torch.randn(64, 6)
    W_true = torch.randn(6, 4)
    Y = X @ W_true
    return model, X, Y


@pytest.mark.parametrize("name", ALL_OPT)
def test_optimizer_reduces_loss(name):
    model, X, Y = _regression()
    opt = build_optimizer(name, model.parameters(), lr=LR[name], weight_decay=0.0)
    loss_fn = nn.MSELoss()
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("name", ALL_OPT)
def test_optimizer_changes_params(name):
    model, X, Y = _regression()
    before = [p.detach().clone() for p in model.parameters()]
    opt = build_optimizer(name, model.parameters(), lr=LR[name])
    for _ in range(5):  # >1 step so SOAP/KL get past their warmup step
        opt.zero_grad()
        nn.MSELoss()(model(X), Y).backward()
        opt.step()
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


@pytest.mark.parametrize("name", ALL_OPT)
def test_optimizer_returns_torch_optimizer(name):
    model, _, _ = _regression()
    opt = build_optimizer(name, model.parameters(), lr=LR[name])
    assert hasattr(opt, "step") and hasattr(opt, "zero_grad")
    assert hasattr(opt, "param_groups") and len(opt.param_groups) >= 1


@pytest.mark.parametrize("name", ALL_OPT)
def test_optimizer_handles_conv_and_norm_params(name):
    """4D conv weights + 1D norm params must not crash any optimizer (hybrid routing)."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3),
    )
    opt = build_optimizer(name, model.parameters(), lr=LR[name])
    X = torch.randn(8, 3, 8, 8)
    Y = torch.randint(0, 3, (8,))
    first = last = None
    for i in range(6):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(X), Y)
        loss.backward()
        opt.step()
        if i == 1:
            first = loss.item()
        last = loss.item()
    assert torch.isfinite(torch.tensor(last)) and last < first  # makes progress, does not diverge


@pytest.mark.parametrize("name", ALL_OPT)
def test_set_lr_affects_all_param_groups(name):
    model, _, _ = _regression()
    opt = build_optimizer(name, model.parameters(), lr=LR[name])
    from optframework.optimizers import set_lr

    set_lr(opt, 0.001234)
    for g in opt.param_groups:
        assert abs(g["lr"] - 0.001234) < 1e-9


@pytest.mark.parametrize("name", ALL_OPT)
def test_state_dict_roundtrip(name):
    model, X, Y = _regression()
    opt = build_optimizer(name, model.parameters(), lr=LR[name])
    for _ in range(3):
        opt.zero_grad()
        nn.MSELoss()(model(X), Y).backward()
        opt.step()
    sd = opt.state_dict()
    assert isinstance(sd, dict)
    # A copy of the model with a fresh optimizer that loads this state must continue exactly as
    # the original does.
    import copy

    twin = copy.deepcopy(model)
    opt2 = build_optimizer(name, twin.parameters(), lr=LR[name])
    opt2.load_state_dict(copy.deepcopy(sd))
    for m, o in ((model, opt), (twin, opt2)):
        for _ in range(2):
            o.zero_grad()
            nn.MSELoss()(m(X), Y).backward()
            o.step()
    for a, b in zip(model.parameters(), twin.parameters()):
        assert torch.equal(a, b)


def test_kl_soap_and_shampoo_are_distinct():
    """KL-SOAP and KL-Shampoo must take different optimization paths."""
    m1, X, Y = _regression()
    m2 = type(m1)(6, 4)
    m2.load_state_dict(m1.state_dict())
    o1 = build_optimizer("kl-soap", m1.parameters(), lr=0.05)
    o2 = build_optimizer("kl-shampoo", m2.parameters(), lr=0.05)
    for _ in range(10):
        for m, o in [(m1, o1), (m2, o2)]:
            o.zero_grad()
            nn.MSELoss()(m(X), Y).backward()
            o.step()
    diff = sum((a - b).abs().sum().item() for a, b in zip(m1.parameters(), m2.parameters()))
    assert diff > 1e-5


@pytest.mark.requires_kl
def test_hybrid_routes_by_shape():
    """The KL builder must route 2D params to the KL optimizer and others to AdamW."""
    from optframework.optimizers import HybridOptimizer

    opt = build_optimizer(
        "kl-soap",
        [nn.Parameter(torch.randn(5, 4)), nn.Parameter(torch.randn(5))],
        lr=0.01,
    )
    assert isinstance(opt, HybridOptimizer)
    assert len(opt.param_groups) >= 1


def test_adamw_matches_torch_reference():
    """Our 'adamw' must be torch.optim.AdamW with identical updates."""
    torch.manual_seed(0)
    a = nn.Linear(4, 3)
    b = nn.Linear(4, 3)
    b.load_state_dict(a.state_dict())
    X = torch.randn(16, 4)
    Y = torch.randn(16, 3)
    oa = build_optimizer("adamw", a.parameters(), lr=0.01, weight_decay=0.01)
    ob = torch.optim.AdamW(b.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(10):
        for m, o in [(a, oa), (b, ob)]:
            o.zero_grad()
            nn.MSELoss()(m(X), Y).backward()
            o.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


@pytest.mark.parametrize("name", ["adamw", "soap", "kl-soap"])
def test_list_betas_builds(name):
    """betas passed as a list (as from the CLI) must build a working optimizer."""
    model = nn.Linear(6, 4)
    opt = build_optimizer(name, model.parameters(), lr=0.01, betas=[0.9, 0.999])
    opt.zero_grad()
    nn.MSELoss()(model(torch.randn(8, 6)), torch.randn(8, 4)).backward()
    opt.step()  # must not raise


@pytest.mark.parametrize("model_name", ["mlp", "cnn", "resnet", "vit"])
@pytest.mark.parametrize("opt_name", ["soap", "kl-soap", "kl-shampoo"])
def test_second_order_optimizers_handle_every_architecture(model_name, opt_name):
    """Every model's parameter shapes (incl. ViT's 3D pos_embed/cls_token and conv 4D kernels)
    must be handled by SOAP and the KL optimizers (via their shape routing)."""
    from optframework.models import build_model

    torch.manual_seed(0)
    model = build_model(model_name, in_channels=3, num_classes=4, image_size=8)
    opt = build_optimizer(opt_name, model.parameters(), lr=0.01)
    X = torch.randn(8, 3, 8, 8)
    Y = torch.randint(0, 4, (8,))
    for _ in range(4):  # >1 step so SOAP/KL pass their warmup step and actually update
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(X), Y).backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("opt_name", ["kl-soap", "kl-shampoo"])
def test_kl_optimizers_handle_3d_parameter(opt_name):
    """The KL optimizers' 3D code path (update_3d_preconditioner) must precondition a genuine
    3D tensor and reduce the loss -- this path is otherwise only reached via grayscale convs."""
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 4, 5))
    target = torch.randn(8, 4, 5)
    opt = build_optimizer(opt_name, [p], lr=0.05)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = ((p - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert torch.isfinite(p).all()
    assert losses[-1] < losses[1]  # makes progress past the skipped warmup step


@pytest.mark.parametrize("opt_name", ["kl-soap", "kl-shampoo"])
def test_kl_optimizers_handle_grayscale_conv_3d_route(opt_name):
    """On 1-channel inputs the first conv weight (C,1,3,3) squeezes to a 3D (C,3,3) tensor and
    is routed into the KL optimizers' 3D path -- exactly what real MNIST/FashionMNIST runs hit.
    Verify the route is taken and training stays finite and makes progress."""
    from optframework.models import build_model
    from optframework.optimizers import _kl_eligible

    torch.manual_seed(0)
    model = build_model("cnn", in_channels=1, num_classes=10, image_size=28)
    assert any(_kl_eligible(prm) and prm.squeeze().dim() == 3 for prm in model.parameters())
    opt = build_optimizer(opt_name, model.parameters(), lr=0.01)
    X = torch.randn(16, 1, 28, 28)
    Y = torch.randint(0, 10, (16,))
    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(X), Y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(torch.isfinite(prm).all() for prm in model.parameters())
    assert losses[-1] < losses[1]
