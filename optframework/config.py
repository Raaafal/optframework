"""The single source of truth for an experiment's settings.

``ExperimentConfig`` carries everything needed to reproduce a run. Its ``run_id`` encodes
the SAM variant, optimizer, model, dataset and seed directly in the results filename, and
``flat_dict`` exposes every setting as a flat, greppable row -- so the SAM variant and
optimizer (and any hyperparameter) are trivial to extract from the logs.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    sam: str = "erm"
    optimizer: str = "adamw"
    model: str = "cnn"
    dataset: str = "cifar10"
    seed: int = 0
    epochs: int = 30
    batch_size: int = 128
    val_batch_size: int = 256
    val_fraction: float = 0.1  # fraction of the training split held out as a validation set
    warmup_epochs: int = 0
    min_lr: float = 0.0
    label_smoothing: float = 0.0
    augment: bool = True
    download: bool = True
    log_sharpness: bool = False  # per-epoch gradient-norm / loss-rise sharpness probe (opt-in)
    hessian_sharpness: bool = False  # per-epoch Hessian lambda_max + trace probe (opt-in, costlier)
    device: str = "cuda"
    num_workers: int = 2
    data_root: str = "./data"
    out_dir: str = "./results"
    # Language-modeling knobs (used only when the dataset is an LM corpus, e.g. wikitext103): the
    # token window per example, optional caps on the number of train/eval blocks to bound a
    # search's per-run cost, and whether to fine-tune from the pretrained GPT-2 weights.
    block_size: int = 1024
    max_train_blocks: int = 0  # 0 = use the whole training split
    max_eval_blocks: int = 0   # 0 = evaluate on the whole val/test split (honest perplexity)
    pretrained: bool = True
    use_compile: bool = False  # torch.compile the LM forward (GPU speedup; eager fallback on error)
    sam_hparams: dict = field(default_factory=dict)
    optimizer_hparams: dict = field(default_factory=dict)

    @property
    def lr(self):
        return self.optimizer_hparams.get("lr")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def flat_dict(self) -> dict:
        """A one-level dict with dotted hyperparameter keys, ideal for pandas/grep."""
        flat = {
            "sam": self.sam, "optimizer": self.optimizer, "model": self.model,
            "dataset": self.dataset, "seed": self.seed, "epochs": self.epochs,
            "batch_size": self.batch_size, "val_batch_size": self.val_batch_size,
            "val_fraction": self.val_fraction,
            "warmup_epochs": self.warmup_epochs, "min_lr": self.min_lr,
            "label_smoothing": self.label_smoothing, "augment": self.augment,
        }
        for k, v in self.sam_hparams.items():
            flat[f"sam.{k}"] = v
        for k, v in self.optimizer_hparams.items():
            flat[f"optimizer.{k}"] = v
        return flat

    def run_name(self) -> str:
        """Human-readable, filesystem-safe identifier embedding the key axes of comparison."""
        return (f"sam={self.sam}__opt={self.optimizer}__model={self.model}"
                f"__data={self.dataset}__seed={self.seed}")

    def run_id(self) -> str:
        """``run_name`` plus a short hash of the full config (so hyperparameter variants
        get distinct files)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        digest = hashlib.md5(blob.encode()).hexdigest()[:8]
        return f"{self.run_name()}__{digest}"
