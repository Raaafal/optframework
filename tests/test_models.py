"""Tests for the tiny models. On the 10-class benchmarks every model stays within the documented
11,650 parameters (the CNN on CIFAR-10 is exactly at it)."""
import pytest
import torch

from optframework.models import build_model, count_parameters, list_models

ALL_MODELS = ["mlp", "cnn", "resnet", "vit"]
PARAM_BUDGET = 11650


@pytest.mark.parametrize("name", ALL_MODELS)
def test_param_budget_cifar(name):
    """CIFAR-10 config (3x32x32, 10 classes) must be <= 11,650 parameters."""
    model = build_model(name, in_channels=3, num_classes=10, image_size=32)
    n = count_parameters(model)
    assert 0 < n <= PARAM_BUDGET, f"{name} has {n} params (budget {PARAM_BUDGET})"


@pytest.mark.parametrize("name", ALL_MODELS)
def test_param_budget_mnist(name):
    """Grayscale 28x28 config must also respect the budget."""
    model = build_model(name, in_channels=1, num_classes=10, image_size=28)
    assert count_parameters(model) <= PARAM_BUDGET


@pytest.mark.parametrize("name", ALL_MODELS)
def test_forward_output_shape(name):
    model = build_model(name, in_channels=3, num_classes=7, image_size=32)
    x = torch.randn(5, 3, 32, 32)
    out = model(x)
    assert out.shape == (5, 7)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_forward_grayscale_shape(name):
    model = build_model(name, in_channels=1, num_classes=10, image_size=28)
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_backward_produces_grads(name):
    model = build_model(name, in_channels=3, num_classes=4, image_size=32)
    out = model(torch.randn(3, 3, 32, 32))
    out.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("name", ALL_MODELS)
def test_deterministic_construction(name):
    torch.manual_seed(123)
    m1 = build_model(name, in_channels=3, num_classes=10, image_size=32)
    torch.manual_seed(123)
    m2 = build_model(name, in_channels=3, num_classes=10, image_size=32)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_count_parameters_matches_manual():
    model = build_model("mlp", in_channels=3, num_classes=10, image_size=32)
    manual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count_parameters(model) == manual


def test_models_are_nn_modules():
    for name in list_models():
        model = build_model(name, in_channels=3, num_classes=10, image_size=32)
        assert isinstance(model, torch.nn.Module)


def test_param_count_independent_of_image_size():
    """Adaptive pooling keeps the parameter count fixed across input resolutions."""
    for name in ALL_MODELS:
        a = count_parameters(build_model(name, in_channels=3, num_classes=10, image_size=32))
        b = count_parameters(build_model(name, in_channels=3, num_classes=10, image_size=64))
        assert a == b


@pytest.mark.parametrize("name", ALL_MODELS)
def test_forward_on_small_input(name):
    """The synthetic dataset is 8x8; every model (incl. ViT, which upsamples) must handle it."""
    model = build_model(name, in_channels=3, num_classes=4, image_size=8)
    out = model(torch.randn(2, 3, 8, 8))
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()


def test_cifar100_heads_exceed_the_10_class_bound():
    """The documented bound is for 10 classes: the head grows with CIFAR-100's 100."""
    assert count_parameters(build_model("mlp", 3, 100, 32)) == 20164
    assert count_parameters(build_model("cnn", 3, 100, 32)) == 16060
    assert max(count_parameters(build_model(m, 3, 10, 32)) for m in ALL_MODELS) == 11650
