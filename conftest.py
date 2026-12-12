"""Pytest configuration: make the package importable and provide shared fixtures."""
import os
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _kl_missing():
    """optframework/_kl.py is not distributed (unlicensed upstream); it is downloaded by
    `python -m optframework.fetch_kl`. Until then, KL-dependent tests skip."""
    import importlib.util

    return importlib.util.find_spec("optframework._kl") is None


def pytest_collection_modifyitems(config, items):
    if not _kl_missing():
        return
    skip = pytest.mark.skip(
        reason="KL optimizers not fetched; run `python -m optframework.fetch_kl`")
    for item in items:
        if (any(s in item.nodeid for s in ("kl-soap", "kl-shampoo", "kl_soap", "kl_shampoo"))
                or item.get_closest_marker("requires_kl")):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _determinism():
    """Reset all RNGs before every test for reproducibility."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    yield


@pytest.fixture
def cpu():
    return torch.device("cpu")


@pytest.fixture
def synth():
    """A tiny, learnable synthetic classification problem (train_loader, val_loader, spec)."""
    from optframework.data import build_synthetic_dataloaders

    return build_synthetic_dataloaders(
        n_train=128, n_val=64, in_channels=3, num_classes=4,
        image_size=8, batch_size=32, seed=0,
    )


@pytest.fixture
def tiny_mlp():
    from optframework.models import build_model

    return build_model("mlp", in_channels=3, num_classes=4, image_size=8)
