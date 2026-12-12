"""Pytest configuration: make the package importable and provide shared fixtures."""
import os
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


KL_REASON = "KL optimizers not fetched; run `python -m optframework.fetch_kl`"
LLM_PACKAGES = ("transformers", "datasets", "tiktoken")


def pytest_addoption(parser):
    parser.addoption("--require-kl", action="store_true", default=False,
                     help="fail, instead of skipping, the tests that need the fetched KL "
                          "optimizers (optframework/_kl.py)")
    parser.addoption("--require-llm", action="store_true", default=False,
                     help="fail, instead of skipping, the tests that need the language-model "
                          "extras (transformers, datasets, tiktoken)")


def _kl_missing():
    """optframework/_kl.py is not distributed (unlicensed upstream); it is downloaded by
    `python -m optframework.fetch_kl`. Until then, KL-dependent tests skip."""
    import importlib.util

    return importlib.util.find_spec("optframework._kl") is None


def pytest_collection_modifyitems(config, items):
    if not _kl_missing() or config.getoption("--require-kl"):
        return
    skip = pytest.mark.skip(reason=KL_REASON)
    for item in items:
        if (any(s in item.nodeid for s in ("kl-soap", "kl-shampoo", "kl_soap", "kl_shampoo"))
                or item.get_closest_marker("requires_kl")):
            item.add_marker(skip)


def _optional_missing(exc, config):
    """The skip reason when a test failed only because an optional component is absent -- the
    fetched KL file, or a language-model extra -- so a test that needs one skips even without a
    marker or a telling name; ``None`` otherwise (and always under --require-kl/--require-llm)."""
    from optframework.optimizers import KLUnavailableError

    if isinstance(exc, KLUnavailableError) and not config.getoption("--require-kl"):
        return KL_REASON
    if (isinstance(exc, ModuleNotFoundError) and exc.name in LLM_PACKAGES
            and not config.getoption("--require-llm")):
        return f"{exc.name} not installed (pip install -r requirements-llm.txt)"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" and call.excinfo is not None:
        reason = _optional_missing(call.excinfo.value, item.config)
        if reason:
            rep.outcome = "skipped"
            rep.longrepr = (str(item.fspath), item.location[1], f"Skipped: {reason}")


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
