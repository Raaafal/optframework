"""Datasets and data loaders.

All loaders yield ``(index, image, label)`` triples: the per-sample index is required by
SAF (which stores a trajectory of past logits per sample) and harmlessly ignored by every
other method. A self-contained, learnable :class:`SyntheticDataset` lets the whole
framework and its test-suite run offline with no downloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "DatasetSpec", "SyntheticDataset", "DATASETS", "dataset_spec",
    "build_dataloaders", "build_synthetic_dataloaders", "list_datasets",
]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    in_channels: int
    num_classes: int
    image_size: int
    mean: Tuple[float, ...] = (0.0,)
    std: Tuple[float, ...] = (1.0,)
    task: str = "classification"  # "classification" (vision) or "lm" (language modeling)
    block_size: int = 0           # LM token window per example (0 for vision); num_classes == vocab


DATASETS = {
    "cifar10": DatasetSpec("cifar10", 3, 10, 32, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": DatasetSpec("cifar100", 3, 100, 32, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "svhn": DatasetSpec("svhn", 3, 10, 32, (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "fashionmnist": DatasetSpec("fashionmnist", 1, 10, 28, (0.2860,), (0.3530,)),
    "mnist": DatasetSpec("mnist", 1, 10, 28, (0.1307,), (0.3081,)),
    "synthetic": DatasetSpec("synthetic", 3, 4, 8),
}


def dataset_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    return DATASETS[name]


def list_datasets():
    return sorted(DATASETS)


class SyntheticDataset(Dataset):
    """Class-conditional Gaussian blobs: each class has a fixed random mean image, so the
    task is separable and a model's accuracy must rise above chance as it learns."""

    def __init__(self, n, in_channels, num_classes, image_size, seed=0, noise=0.6, means_seed=1234):
        # The class prototypes come from a fixed ``means_seed`` so that train and val splits
        # (which use different ``seed`` for their instances) share the same distribution.
        gm = torch.Generator().manual_seed(means_seed)
        g = torch.Generator().manual_seed(seed)
        shape = (in_channels, image_size, image_size)
        means = torch.randn(num_classes, *shape, generator=gm)
        self.labels = torch.randint(0, num_classes, (n,), generator=g)
        self.images = means[self.labels] + noise * torch.randn(n, *shape, generator=g)

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, i):
        return i, self.images[i], int(self.labels[i])


class IndexedDataset(Dataset):
    """Wrap a ``(image, label)`` dataset to also return the sample index."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return i, x, y


def build_synthetic_dataloaders(n_train, n_val, in_channels, num_classes, image_size,
                                batch_size, seed=0):
    spec = DatasetSpec("synthetic", in_channels, num_classes, image_size)
    train = SyntheticDataset(n_train, in_channels, num_classes, image_size, seed=seed)
    val = SyntheticDataset(n_val, in_channels, num_classes, image_size, seed=seed + 10000)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, spec


def _transforms(spec: DatasetSpec, train: bool, augment: bool):
    from torchvision import transforms

    ops = []
    if train and augment:
        pad = spec.image_size // 8
        ops.append(transforms.RandomCrop(spec.image_size, padding=pad))
        if spec.in_channels == 3 and spec.name != "svhn":
            ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)]
    return transforms.Compose(ops)


def _torchvision_dataset(name, spec, root, train, augment, download):
    import torchvision.datasets as tvd

    tf = _transforms(spec, train, augment)
    if name in ("cifar10", "cifar100"):
        cls = {"cifar10": tvd.CIFAR10, "cifar100": tvd.CIFAR100}[name]
        return cls(root=root, train=train, transform=tf, download=download)
    if name == "svhn":
        return tvd.SVHN(root=root, split="train" if train else "test", transform=tf, download=download)
    if name == "mnist":
        return tvd.MNIST(root=root, train=train, transform=tf, download=download)
    if name == "fashionmnist":
        return tvd.FashionMNIST(root=root, train=train, transform=tf, download=download)
    raise KeyError(name)


def build_dataloaders(name, batch_size=128, data_root="./data", augment=True, download=True,
                      num_workers=0, val_batch_size=None, seed=0, val_fraction=0.1,
                      block_size=1024, max_train_blocks=0, max_eval_blocks=0):
    """Build ``(train_loader, val_loader, test_loader, spec)``.

    A *validation* set is carved off the official training split (deterministically, by ``seed``)
    and gets the same clean transforms as the test set, so model selection (best epoch) can use
    validation while the held-out official *test* split is reported untouched. For the real
    datasets, ``val_fraction=0`` disables the held-out split and aliases validation to the test set
    (the older behaviour); the self-contained synthetic dataset always draws three independent
    splits, so its validation is never the test set regardless of ``val_fraction``.

    Language-modeling corpora (e.g. ``wikitext103``) are routed to the tokenised-block pipeline in
    :mod:`optframework.text_data` and return a ``task="lm"`` spec whose ``num_classes`` is the
    tokenizer vocabulary; everything below is the vision/classification path, unchanged.
    """
    from .text_data import is_lm_dataset
    if is_lm_dataset(name):
        from .text_data import build_lm_dataloaders
        tr, va, te, lmspec = build_lm_dataloaders(
            name, batch_size=batch_size, data_root=data_root, block_size=block_size,
            max_train_blocks=max_train_blocks, max_eval_blocks=max_eval_blocks,
            num_workers=num_workers, val_batch_size=val_batch_size, seed=seed, download=download)
        return tr, va, te, DatasetSpec(
            name=lmspec.name, in_channels=0, num_classes=lmspec.vocab_size,
            image_size=lmspec.block_size, task="lm", block_size=lmspec.block_size)

    spec = dataset_spec(name)
    eval_bs = val_batch_size or 2 * batch_size

    def _loader(ds, shuffle):
        return DataLoader(ds, batch_size=(batch_size if shuffle else eval_bs), shuffle=shuffle,
                          num_workers=num_workers)

    if name == "synthetic":
        n_val = max(1, int(round(512 * val_fraction))) if val_fraction > 0 else 256
        train = SyntheticDataset(512, spec.in_channels, spec.num_classes, spec.image_size, seed=seed)
        val = SyntheticDataset(n_val, spec.in_channels, spec.num_classes, spec.image_size,
                               seed=seed + 10000)
        test = SyntheticDataset(256, spec.in_channels, spec.num_classes, spec.image_size,
                                seed=seed + 20000)
        return (_loader(train, True), _loader(val, False), _loader(test, False), spec)

    test_ds = IndexedDataset(_torchvision_dataset(name, spec, data_root, False, False, download))
    full_train = _torchvision_dataset(name, spec, data_root, True, augment, download)
    if val_fraction and val_fraction > 0:
        from torch.utils.data import Subset

        # Hold out a clean (un-augmented) validation slice of the training split. Two views of the
        # same underlying data -- augmented for the train indices, clean for the val indices -- so
        # validation is never measured under train-time augmentation.
        clean_train = _torchvision_dataset(name, spec, data_root, True, False, download)
        n_total = len(full_train)
        n_val = min(max(1, int(round(n_total * val_fraction))), n_total - 1)  # keep >=1 train sample
        perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed)).tolist()
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        train_ds = IndexedDataset(Subset(full_train, train_idx))
        val_ds = IndexedDataset(Subset(clean_train, val_idx))
    else:
        train_ds = IndexedDataset(full_train)
        val_ds = test_ds  # no held-out validation: validation aliases the test set
    return (_loader(train_ds, True), _loader(val_ds, False), _loader(test_ds, False), spec)
