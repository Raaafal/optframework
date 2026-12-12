"""Tests for the four name->builder registries that make the framework configurable."""
import pytest

from optframework.models import MODELS, build_model, list_models
from optframework.data import DATASETS, list_datasets
from optframework.optimizers import OPTIMIZERS, build_optimizer, list_optimizers
from optframework.sam import SAM_METHODS, build_method, list_methods


def test_optimizer_registry_contains_required():
    for name in ["adamw", "sgd", "soap", "kl-soap", "kl-shampoo"]:
        assert name in OPTIMIZERS


def test_sam_registry_contains_required():
    for name in ["erm", "sam", "asam", "looksam", "msam", "saf", "mesa"]:
        assert name in SAM_METHODS


def test_model_registry_contains_required():
    for name in ["mlp", "cnn", "resnet", "vit"]:
        assert name in MODELS


def test_dataset_registry_contains_required():
    for name in ["cifar10", "fashionmnist", "mnist", "synthetic"]:
        assert name in DATASETS


def test_list_helpers_match_keys():
    assert set(list_models()) == set(MODELS)
    assert set(list_optimizers()) == set(OPTIMIZERS)
    assert set(list_methods()) == set(SAM_METHODS)
    assert set(list_datasets()) == set(DATASETS)


def test_registry_names_are_lowercase_and_unambiguous():
    """Names are lower-case command-line words, and no two of them share a printed name or
    collide across registries (a figure label or a --only value must name one thing)."""
    from optframework.plots import DISPLAY

    names = [k for reg in (MODELS, OPTIMIZERS, SAM_METHODS, DATASETS) for k in reg]
    assert all(k == k.lower() for k in names)
    assert len(names) == len(set(names))
    shown = [DISPLAY[k] for k in names if k in DISPLAY]
    assert len(shown) == len(set(shown))
    assert all(k in DISPLAY for k in list(OPTIMIZERS) + list(SAM_METHODS))


def test_build_unknown_optimizer_raises():
    import torch

    p = [torch.nn.Parameter(torch.zeros(2, 2))]
    with pytest.raises((KeyError, ValueError)):
        build_optimizer("does-not-exist", p, lr=0.1)


def test_build_unknown_method_raises():
    with pytest.raises((KeyError, ValueError)):
        build_method("does-not-exist", model=None, base_optimizer=None)


def test_build_unknown_model_raises():
    with pytest.raises((KeyError, ValueError)):
        build_model("does-not-exist", in_channels=3, num_classes=10, image_size=32)


def test_registries_are_nonempty():
    assert len(OPTIMIZERS) >= 5
    assert len(SAM_METHODS) >= 7
    assert len(MODELS) >= 4
    assert len(DATASETS) >= 4
