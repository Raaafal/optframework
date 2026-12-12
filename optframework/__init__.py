"""A minimal, transparent framework for benchmarking optimizers and SAM variants.

Public API:
    build_model, count_parameters          -- tiny models (<= 15000 parameters)
    build_dataloaders, dataset_spec        -- datasets (CIFAR-10, MNIST, ... + synthetic)
    build_optimizer, set_lr                -- optimizers (AdamW, SGD, SOAP, KL-SOAP, KL-Shampoo)
    build_method                           -- SAM variants (ERM, SAM, ASAM, LookSAM, MSAM, SAF, MESA)
    ExperimentConfig, Trainer, run_experiment
"""
from .config import ExperimentConfig
from .data import build_dataloaders, dataset_spec, list_datasets
from .models import build_model, count_parameters, list_models
from .optimizers import build_optimizer, list_optimizers, set_lr
from .sam import build_method, list_methods
from .train import Trainer, hessian_eig_and_trace, run_experiment

__version__ = "0.1.0"

__all__ = [
    "build_model", "count_parameters", "list_models",
    "build_dataloaders", "dataset_spec", "list_datasets",
    "build_optimizer", "set_lr", "list_optimizers",
    "build_method", "list_methods",
    "ExperimentConfig", "Trainer", "run_experiment",
    "hessian_eig_and_trace",
]
