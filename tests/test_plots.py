"""Smoke tests for the figure suite: every plot must run on a representative index and write a
file. (Numerical correctness of the underlying statistics is covered in test_analysis.py.)"""
import numpy as np
import pandas as pd
import pytest

from optframework import plots as P


def _base(n, **cols):
    rng = np.random.default_rng(0)
    d = dict(model="resnet", dataset="cifar10", best_val_acc=rng.uniform(.4, .7, n),
             test_acc_at_best_val=rng.uniform(.4, .7, n), seed=rng.integers(0, 3, n))
    d.update(cols)
    return pd.DataFrame(d)


def _exists(path):
    import os

    return path is not None and os.path.exists(path)


def test_lr_sensitivity_plot(tmp_path):
    rows = []
    for opt in ("adamw", "sgd", "soap"):
        for lr in np.geomspace(1e-4, 1e-1, 6):
            for seed in range(3):
                rows.append(dict(sam="erm", optimizer=opt, model="resnet", dataset="cifar10",
                                 seed=seed, **{"optimizer.lr": lr},
                                 test_acc_at_best_val=0.6 - 0.2 * (np.log10(lr) + 2.5) ** 2 / 4
                                 + 0.01 * seed, best_val_acc=0.6))
    out = P.lr_sensitivity(pd.DataFrame(rows), str(tmp_path / "lr"), model="resnet",
                           dataset="cifar10")
    assert _exists(out)


def test_rho_sensitivity_plot(tmp_path):
    rows = []
    for sam in ("sam", "asam", "msam"):
        for rho in np.geomspace(1e-2, 1.0, 6):
            for seed in range(3):
                rows.append(dict(sam=sam, optimizer="adamw", model="resnet", dataset="cifar10",
                                 seed=seed, **{"sam.rho": rho},
                                 test_acc_at_best_val=0.6 + 0.02 * seed, best_val_acc=0.6))
    for seed in range(3):
        rows.append(dict(sam="erm", optimizer="adamw", model="resnet", dataset="cifar10",
                         seed=seed, test_acc_at_best_val=0.55, best_val_acc=0.55))
    out = P.rho_sensitivity(pd.DataFrame(rows), str(tmp_path / "rho"), optimizer="adamw",
                            model="resnet", dataset="cifar10", variants=("sam", "asam", "msam"))
    assert _exists(out)


def test_interaction_heatmap_plot(tmp_path):
    rows = []
    for lr in np.geomspace(1e-3, 1e-1, 5):
        for rho in np.geomspace(1e-2, 1.0, 5):
            for seed in range(2):
                rows.append(dict(sam="sam", optimizer="adamw", model="resnet", dataset="cifar10",
                                 seed=seed, **{"optimizer.lr": lr, "sam.rho": rho},
                                 test_acc_at_best_val=0.6 + 0.01 * seed, best_val_acc=0.6))
    out = P.interaction_heatmap(pd.DataFrame(rows), str(tmp_path / "int"), sam="sam",
                                optimizer="adamw", model="resnet", dataset="cifar10")
    assert _exists(out)


def test_expected_performance_plot(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for sam in ("sam", "mesa"):
        for trial in range(16):
            for seed in range(2):
                rows.append(dict(sam=sam, optimizer="adamw", model="resnet", dataset="cifar10",
                                 seed=seed, **{"sam.rho": 10 ** rng.uniform(-2, 0)},
                                 best_val_acc=rng.uniform(.5, .7), test_acc_at_best_val=.6))
    out = P.expected_performance(pd.DataFrame(rows), str(tmp_path / "evp"), optimizer="adamw",
                                 model="resnet", dataset="cifar10", methods=["sam", "mesa"])
    assert _exists(out)


def test_partial_dependence_plot(tmp_path):
    from optframework.search import SAM_SPACES

    rng = np.random.default_rng(0)
    hps = SAM_SPACES["mesa"].sobol(32, seed=0)
    rows = []
    for hp in hps:
        for seed in range(2):
            rows.append(dict(sam="mesa", optimizer="adamw", model="resnet", dataset="cifar10",
                             seed=seed, best_val_acc=rng.uniform(.5, .7),
                             test_acc_at_best_val=.6, **{f"sam.{k}": v for k, v in hp.items()}))
    out = P.partial_dependence(pd.DataFrame(rows), str(tmp_path / "pd"), target="sam",
                               name="mesa", optimizer="adamw", model="resnet", dataset="cifar10")
    assert _exists(out)


def _matrix_index(with_sharpness=False, models=("resnet", "cnn")):
    rng = np.random.default_rng(1)
    rows = []
    for model in models:
        for opt in ("adamw", "sgd", "soap"):
            for sam in ("erm", "sam", "mesa"):
                for seed in range(3):
                    r = dict(sam=sam, optimizer=opt, model=model, dataset="cifar10", seed=seed,
                             best_val_acc=rng.uniform(.5, .7), test_acc_at_best_val=rng.uniform(.5, .7),
                             total_train_flops=float(rng.uniform(1e12, 4e12)),
                             backward_passes=int(rng.integers(1000, 3000)))
                    if with_sharpness:
                        r["final_hessian_lambda_max"] = float(rng.uniform(1, 50))
                    rows.append(r)
    return pd.DataFrame(rows)


def test_pareto_plot(tmp_path):
    out = P.pareto(_matrix_index(), str(tmp_path / "pareto"), model="resnet", dataset="cifar10")
    assert _exists(out)


def test_headline_heatmap_plot(tmp_path):
    out = P.headline_heatmap(_matrix_index(), str(tmp_path / "head"), dataset="cifar10")
    assert _exists(out)


def test_rank_summary_plot(tmp_path):
    assert _exists(P.rank_summary(_matrix_index(), str(tmp_path / "rank_sam"), by="sam"))
    assert _exists(P.rank_summary(_matrix_index(), str(tmp_path / "rank_opt"), by="optimizer"))


def test_sharpness_generalization_plot(tmp_path):
    out = P.sharpness_generalization(_matrix_index(with_sharpness=True),
                                     str(tmp_path / "sharp"), model="resnet", dataset="cifar10")
    assert _exists(out)


def test_plot_returns_none_on_empty_slice(tmp_path):
    # A slice with no matching rows should return None, not raise.
    empty = _base(0, sam=[], optimizer=[])
    assert P.lr_sensitivity(empty, str(tmp_path / "none"), model="resnet", dataset="cifar10") is None
