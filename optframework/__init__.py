"""A minimal, transparent framework for benchmarking optimizers and SAM variants.

Public API:
    build_model, count_parameters          -- tiny vision models (11,650 parameters at most on 10 classes)
    build_dataloaders, dataset_spec        -- datasets (CIFAR-10, MNIST, ... + synthetic)
    build_optimizer, set_lr                -- optimizers (AdamW, SGD, SOAP, KL-SOAP, KL-Shampoo)
    build_method                           -- SAM variants (ERM, SAM, ASAM, LookSAM, MSAM, SAF, MESA)
    ExperimentConfig, Trainer, run_experiment

The torch-dependent names are imported on first use, so ``python -m optframework.fetch_kl``
(standard library only) runs before PyTorch is installed.
"""
from .config import ExperimentConfig

__version__ = "1.0.0"

_LAZY = {
    "build_dataloaders": "data", "dataset_spec": "data", "list_datasets": "data",
    "build_model": "models", "count_parameters": "models", "list_models": "models",
    "build_optimizer": "optimizers", "list_optimizers": "optimizers", "set_lr": "optimizers",
    "build_method": "sam", "list_methods": "sam",
    "Trainer": "train", "hessian_eig_and_trace": "train", "run_experiment": "train",
}

__all__ = [
    "build_model", "count_parameters", "list_models",
    "build_dataloaders", "dataset_spec", "list_datasets",
    "build_optimizer", "set_lr", "list_optimizers",
    "build_method", "list_methods",
    "ExperimentConfig", "Trainer", "run_experiment",
    "hessian_eig_and_trace",
]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
