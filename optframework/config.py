"""The single source of truth for an experiment's settings.

``ExperimentConfig`` carries everything needed to reproduce a run. Its ``run_id`` encodes
the SAM variant, optimizer, model, dataset and seed directly in the results filename, and
``flat_dict`` exposes every setting as a flat, greppable row -- so the SAM variant and
optimizer (and any hyperparameter) are trivial to extract from the logs.

Two notions of "the same run" are kept apart. ``run_id`` names a run's files: it hashes the
whole config, so it changes with anything, even the output directory. Resume and
de-duplication instead compare :func:`experiment_identity`: the settings that decide what a run
computes, with the places and means of execution (output and data directories, the download
flag, dataloader workers, the device index) left out.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field

# Fields added after the published runs. ``run_id`` leaves a field out while it holds the value
# listed here, so the run id of every configuration that does not use it is unchanged and the
# committed records keep matching their file names.
_OPTIONAL_FIELDS = {"deterministic": False, "fp32_lm_loss": False}

# Settings that say where and how a run executes, not what it computes; the experiment identity
# leaves them out. ``num_workers`` changes which dataloader worker draws a sample's augmentation,
# so it changes a run's exact numbers the way GPU nondeterminism does, not the experiment.
EXECUTION_FIELDS = ("out_dir", "data_root", "download", "num_workers")

# Floating-point settings are compared to this relative tolerance: a log-spaced grid value can
# differ in its last bit between NumPy versions, and a value read back through pandas in its last
# digits, while distinct hyperparameter values differ by far more.
FLOAT_RTOL = 1e-9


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
    out_dir: str = "./runs"
    # Language-modeling knobs (used only when the dataset is an LM corpus, e.g. wikitext103): the
    # token window per example, optional caps on the number of train/eval blocks to bound a
    # search's per-run cost, and whether to fine-tune from the pretrained GPT-2 weights.
    block_size: int = 1024
    max_train_blocks: int = 0  # 0 = use the whole training split
    max_eval_blocks: int = 0   # 0 = evaluate on the whole val/test split (honest perplexity)
    pretrained: bool = True
    use_compile: bool = False  # torch.compile the LM forward (GPU speedup; eager fallback on error)
    # Opt-in settings added after the published runs (see _OPTIONAL_FIELDS): deterministic
    # algorithms and cuDNN flags, and the language-model loss computed from float32 logits
    # instead of the bfloat16 logits of the autocast forward.
    deterministic: bool = False
    fp32_lm_loss: bool = False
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
            # Settings beyond the hyperparameters that change what a run computes (the language
            # data budget and model start) or what it records (the probes), so the analysis can
            # tell runs apart that differ only in them.
            "block_size": self.block_size, "max_train_blocks": self.max_train_blocks,
            "max_eval_blocks": self.max_eval_blocks, "pretrained": self.pretrained,
            "use_compile": self.use_compile, "log_sharpness": self.log_sharpness,
            "hessian_sharpness": self.hessian_sharpness,
            "deterministic": self.deterministic, "fp32_lm_loss": self.fp32_lm_loss,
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
        get distinct files). Completed runs are recognised by :meth:`identity`, not by this."""
        d = self.to_dict()
        for k, v in _OPTIONAL_FIELDS.items():
            if d.get(k) == v:
                d.pop(k)
        blob = json.dumps(d, sort_keys=True, default=str)
        return f"{self.run_name()}__{_md5_hex(blob)[:8]}"

    def identity(self) -> dict:
        """The settings that decide what this run computes (:func:`experiment_identity`)."""
        return experiment_identity(self.to_dict())


def _md5_hex(text: str) -> str:
    # A file-name digest, not a security use: usedforsecurity=False keeps it available on
    # FIPS-mode Python builds, and the digest is the same either way.
    try:
        h = hashlib.md5(text.encode(), usedforsecurity=False)
    except TypeError:  # an interpreter whose hashlib lacks the keyword
        h = hashlib.md5(text.encode())
    return h.hexdigest()


def experiment_identity(config: dict) -> dict:
    """What a run computes, from a config dict (``ExperimentConfig.to_dict()`` or the ``config``
    of a run record).

    The execution fields (:data:`EXECUTION_FIELDS`) are dropped and the device is reduced to its
    type (``cuda:1`` -> ``cuda``; a CPU run stays distinct from a GPU run). A field the record
    predates takes its default: a record written before the language-model fields existed
    describes a run that used the defaults."""
    defaults = ExperimentConfig().to_dict()
    out = {**defaults, **{k: v for k, v in config.items() if k in defaults}}
    for k in EXECUTION_FIELDS:
        out.pop(k, None)
    out["device"] = str(out["device"]).split(":")[0]
    return out


def identity_signature(identity: dict) -> tuple[str, tuple]:
    """Split an identity into its exact part and its numbers: ``(skeleton, numbers)``.

    The skeleton is the identity as canonical JSON with every number replaced by ``#``; two
    identities can only be equal if their skeletons are, and their numbers then decide
    (:func:`numbers_match`). Booleans and strings stay in the skeleton."""
    numbers: list[float] = []

    def walk(o):
        if o is None or isinstance(o, (bool, str)):
            return o
        if isinstance(o, (int, float)):
            numbers.append(float(o))
            return "#"
        if isinstance(o, dict):
            return {str(k): walk(o[k]) for k in sorted(o, key=str)}
        if isinstance(o, (list, tuple)):
            return [walk(v) for v in o]
        return str(o)

    return json.dumps(walk(identity), sort_keys=True), tuple(numbers)


def numbers_match(a: tuple, b: tuple) -> bool:
    """Whether two number vectors from :func:`identity_signature` describe the same settings:
    integral values must be equal (``3 == 3.0``), others equal to :data:`FLOAT_RTOL`."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if float(x).is_integer() and float(y).is_integer():
            return False
        if not math.isclose(x, y, rel_tol=FLOAT_RTOL, abs_tol=0.0):
            return False
    return True


def same_experiment(a: dict, b: dict) -> bool:
    """Whether two config dicts describe the same experiment (:func:`experiment_identity`)."""
    sa, na = identity_signature(experiment_identity(a))
    sb, nb = identity_signature(experiment_identity(b))
    return sa == sb and numbers_match(na, nb)
