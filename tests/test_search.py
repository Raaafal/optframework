"""Tests for the declarative search spaces and the grid / Sobol samplers."""
import math

import pytest

from optframework.config import ExperimentConfig
from optframework.search import (OPT_SPACES, SAM_SPACES, Param, SearchSpace, axis_space,
                                 lr_space, space_for, to_config)


# -- Param ----------------------------------------------------------------------------------
def test_param_log_maps_unit_interval_to_endpoints():
    p = Param.log("lr", 1e-4, 1e-1)
    assert math.isclose(p.from_unit(0.0), 1e-4, rel_tol=1e-9)
    assert math.isclose(p.from_unit(1.0), 1e-1, rel_tol=1e-9)
    assert math.isclose(p.from_unit(0.5), math.sqrt(1e-4 * 1e-1), rel_tol=1e-9)  # geometric mid


def test_param_linear_and_choice_and_const():
    assert Param.lin("a", 0.0, 1.0).from_unit(0.25) == 0.25
    c = Param.choice("k", [2, 3, 5, 10])
    assert c.from_unit(0.0) == 2 and c.from_unit(0.999) == 10
    assert Param.const("x", 7).from_unit(0.4) == 7
    assert not Param.const("x", 7).is_dim and Param.log("y", 1, 2).is_dim


def test_param_grid_spacing():
    g = Param.log("lr", 1e-3, 1.0).grid(4)
    assert math.isclose(g[0], 1e-3) and math.isclose(g[-1], 1.0)
    assert Param.choice("k", [1, 2, 3]).grid(99) == [1, 2, 3]   # choice ignores n
    assert Param.const("c", 5).grid(10) == [5]


# -- SearchSpace.sobol ----------------------------------------------------------------------
def test_sobol_count_keys_and_reproducible():
    sp = SAM_SPACES["looksam"]
    a = sp.sobol(8, seed=0)
    b = sp.sobol(8, seed=0)
    assert len(a) == 8 and a == b                              # deterministic given the seed
    assert set(a[0]) == set(sp.names)                          # every dimension present
    for hp in a:                                               # values inside the declared ranges
        assert 1e-2 <= hp["rho"] <= 1.0
        assert 0.1 <= hp["alpha"] <= 0.95
        assert hp["k"] in (2, 3, 5, 10)


def test_sobol_different_seed_differs():
    sp = SAM_SPACES["mesa"]
    assert sp.sobol(8, seed=0) != sp.sobol(8, seed=1)


def test_sobol_erm_is_single_empty_config():
    assert SAM_SPACES["erm"].sobol(16) == [{}]


def test_sobol_includes_const_dimensions():
    sp = SearchSpace("optimizer", [Param.log("lr", 1e-3, 1e-1), Param.const("eps", 1e-8)])
    pts = sp.sobol(4, seed=0)
    assert all(hp["eps"] == 1e-8 for hp in pts) and all("lr" in hp for hp in pts)


# -- SearchSpace.grid -----------------------------------------------------------------------
def test_grid_cartesian_product_size():
    sp = SearchSpace("x", [Param.log("a", 1e-3, 1.0), Param.lin("b", 0.0, 1.0)])
    assert len(sp.grid({"a": 5, "b": 4})) == 20
    assert len(sp.grid(3)) == 9


def test_grid_one_dimensional_sweep():
    g = SAM_SPACES["sam"].grid(7)                              # rho is the only dimension
    assert len(g) == 7 and all(set(hp) == {"rho"} for hp in g)


# -- axis_space / lr_space ------------------------------------------------------------------
def test_axis_space_pins_other_dims_to_defaults():
    sp = axis_space("sam", "looksam", "rho")
    g = sp.grid(5)
    assert len(g) == 5
    for hp in g:                                               # alpha and k held at their defaults
        assert hp["alpha"] == 0.7 and hp["k"] == 5
    assert {hp["rho"] for hp in g}.__len__() == 5             # rho varies


def test_lr_space_defaults_to_optimizer_range():
    for opt in OPT_SPACES:
        g = lr_space(opt).grid(6)
        assert len(g) == 6 and all("lr" in hp for hp in g)


# -- to_config ------------------------------------------------------------------------------
def test_to_config_routes_hparams_to_target():
    c_sam = to_config("sam", sam="sam", optimizer="adamw", model="resnet", dataset="cifar10",
                      seed=3, hparams={"rho": 0.07}, epochs=5, out_dir="/tmp/x")
    assert isinstance(c_sam, ExperimentConfig)
    assert c_sam.sam_hparams == {"rho": 0.07} and "rho" not in c_sam.optimizer_hparams

    c_opt = to_config("optimizer", sam="erm", optimizer="soap", model="cnn", dataset="mnist",
                      seed=0, hparams={"lr": 0.003, "betas": [0.95, 0.95]}, epochs=5,
                      out_dir="/tmp/x")
    assert c_opt.optimizer_hparams["lr"] == 0.003 and c_opt.sam_hparams == {}


def test_to_config_merges_fixed_counterpart_hparams():
    c = to_config("sam", sam="sam", optimizer="adamw", model="resnet", dataset="cifar10",
                  seed=0, hparams={"rho": 0.05}, epochs=5, out_dir="/tmp/x",
                  optimizer_hparams={"lr": 0.001})
    assert c.optimizer_hparams == {"lr": 0.001} and c.sam_hparams == {"rho": 0.05}


# -- registries -----------------------------------------------------------------------------
def test_every_method_and_optimizer_has_a_space():
    from optframework.sam import SAM_METHODS
    from optframework.optimizers import OPTIMIZERS

    assert set(SAM_SPACES) == set(SAM_METHODS)
    assert set(OPT_SPACES) == set(OPTIMIZERS)


def test_space_for_unknown_raises():
    with pytest.raises(KeyError):
        space_for("sam", "nope")
