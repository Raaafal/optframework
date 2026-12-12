"""Tests for datasets, specs and the index-returning loaders required by SAF."""
import torch
from torch.utils.data import Dataset

from optframework.data import (
    DatasetSpec,
    SyntheticDataset,
    build_dataloaders,
    build_synthetic_dataloaders,
    dataset_spec,
    list_datasets,
)


def test_build_dataloaders_returns_distinct_train_val_test():
    train, val, test, spec = build_dataloaders("synthetic", batch_size=16, val_fraction=0.1)
    assert len(train.dataset) == 512
    assert len(val.dataset) == round(512 * 0.1)   # held-out validation slice
    assert len(test.dataset) == 256
    assert val.dataset is not test.dataset         # validation and test are different data


def test_val_fraction_changes_validation_size():
    _, val_a, _, _ = build_dataloaders("synthetic", batch_size=16, val_fraction=0.1)
    _, val_b, _, _ = build_dataloaders("synthetic", batch_size=16, val_fraction=0.25)
    assert len(val_b.dataset) > len(val_a.dataset)


def test_real_dataset_val_is_carved_from_train(monkeypatch):
    """For real datasets the validation slice must be carved out of the official *training* split
    (disjoint from the kept training data), and the per-sample indices the training loader yields
    -- which SAF uses to address its memory -- must be contiguous [0, n_train)."""
    import optframework.data as data_mod

    class _Fake(Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return torch.zeros(3, 8, 8) + i, i % 4  # encode the original index in the pixels

    monkeypatch.setattr(data_mod, "_torchvision_dataset",
                        lambda name, spec, root, train, augment, download: _Fake(100 if train else 30))
    train, val, test, _ = build_dataloaders("cifar10", batch_size=8, val_fraction=0.2, seed=0)
    assert len(train.dataset) + len(val.dataset) == 100   # carved from the 100-sample train split
    assert len(test.dataset) == 30

    def originals(loader):
        s = set()
        for _, x, _ in loader:
            s.update(int(x[b, 0, 0, 0]) for b in range(x.shape[0]))
        return s

    assert originals(train).isdisjoint(originals(val))    # validation never overlaps training
    saf_idx = set()
    for idx, _, _ in train:
        saf_idx.update(idx.tolist())
    assert saf_idx == set(range(len(train.dataset)))      # contiguous indices for SAF's memory


def test_synthetic_dataset_item_shapes():
    ds = SyntheticDataset(n=20, in_channels=3, num_classes=4, image_size=8, seed=0)
    idx, x, y = ds[3]
    assert idx == 3
    assert x.shape == (3, 8, 8)
    assert 0 <= int(y) < 4
    assert len(ds) == 20


def test_synthetic_loader_yields_index_batch():
    train, val, spec = build_synthetic_dataloaders(
        n_train=40, n_val=20, in_channels=1, num_classes=3, image_size=8, batch_size=8, seed=0
    )
    idx, x, y = next(iter(train))
    assert idx.shape == (8,)
    assert x.shape == (8, 1, 8, 8)
    assert y.shape == (8,)
    assert idx.dtype == torch.long


def test_synthetic_indices_cover_full_range():
    train, _, _ = build_synthetic_dataloaders(
        n_train=30, n_val=10, in_channels=3, num_classes=2, image_size=8, batch_size=10, seed=1
    )
    seen = set()
    for idx, _, _ in train:
        seen.update(idx.tolist())
    assert seen == set(range(30))


def test_spec_fields():
    train, val, spec = build_synthetic_dataloaders(
        n_train=10, n_val=10, in_channels=3, num_classes=5, image_size=8, batch_size=5, seed=0
    )
    assert isinstance(spec, DatasetSpec)
    assert spec.in_channels == 3
    assert spec.num_classes == 5
    assert spec.image_size == 8


def test_dataset_spec_lookup_for_real_datasets():
    for name, ic, nc in [("cifar10", 3, 10), ("mnist", 1, 10), ("fashionmnist", 1, 10)]:
        spec = dataset_spec(name)
        assert spec.in_channels == ic
        assert spec.num_classes == nc


def test_cifar100_spec_present():
    spec = dataset_spec("cifar100")
    assert spec.num_classes == 100
    assert spec.in_channels == 3


def test_synthetic_is_learnable():
    """Class-conditional means make the synthetic task separable: a nearest-mean rule beats chance."""
    ds = SyntheticDataset(n=400, in_channels=3, num_classes=4, image_size=8, seed=0)
    xs = torch.stack([ds[i][1] for i in range(len(ds))])
    ys = torch.tensor([ds[i][2] for i in range(len(ds))])
    means = torch.stack([xs[ys == c].mean(0) for c in range(4)])
    flat = xs.flatten(1)
    dist = torch.cdist(flat, means.flatten(1))
    acc = (dist.argmin(1) == ys).float().mean().item()
    assert acc > 0.5


def test_synthetic_reproducible():
    a = SyntheticDataset(n=10, in_channels=3, num_classes=4, image_size=8, seed=7)
    b = SyntheticDataset(n=10, in_channels=3, num_classes=4, image_size=8, seed=7)
    assert torch.equal(a[0][1], b[0][1])


def test_synthetic_different_seed_differs():
    a = SyntheticDataset(n=10, in_channels=3, num_classes=4, image_size=8, seed=1)
    b = SyntheticDataset(n=10, in_channels=3, num_classes=4, image_size=8, seed=2)
    assert not torch.equal(a[0][1], b[0][1])


def test_val_loader_not_empty():
    train, val, spec = build_synthetic_dataloaders(
        n_train=20, n_val=16, in_channels=3, num_classes=4, image_size=8, batch_size=8, seed=0
    )
    batches = list(val)
    assert len(batches) >= 1
    total = sum(b[1].shape[0] for b in batches)
    assert total == 16


def test_list_datasets_returns_names():
    names = list_datasets()
    assert "synthetic" in names and "cifar10" in names
