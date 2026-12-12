"""Tests for the KL fetch-at-install machinery (offline; no network access)."""
import re
import sys

import pytest
import torch

from optframework import fetch_kl
from optframework.optimizers import build_optimizer


def test_pinned_constants_are_well_formed():
    assert re.fullmatch(r"[0-9a-f]{40}", fetch_kl.PINNED_COMMIT)
    assert re.fullmatch(r"[0-9a-f]{64}", fetch_kl.UPSTREAM_SHA256)
    assert re.fullmatch(r"[0-9a-f]{64}", fetch_kl.RESULT_SHA256)
    assert fetch_kl.PINNED_COMMIT in fetch_kl.RAW_URL


def test_kl_builder_error_points_to_fetch_kl(monkeypatch):
    """Without _kl.py, building a KL optimizer must explain how to get it."""
    # Simulate the not-yet-fetched state even when the file is present: a None entry in
    # sys.modules makes `from ._kl import KLOpt` raise ImportError.
    monkeypatch.delitem(sys.modules, "optframework._kl", raising=False)
    monkeypatch.setitem(sys.modules, "optframework._kl", None)
    with pytest.raises(RuntimeError, match="fetch_kl"):
        build_optimizer("kl-soap", [torch.nn.Parameter(torch.randn(4, 3))], lr=0.01)


def test_non_kl_optimizers_do_not_need_kl(monkeypatch):
    monkeypatch.setitem(sys.modules, "optframework._kl", None)
    p = [torch.nn.Parameter(torch.randn(4, 3))]
    for name in ("adamw", "sgd", "soap"):
        assert build_optimizer(name, p, lr=0.01) is not None
