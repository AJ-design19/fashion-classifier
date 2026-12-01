"""Data layer: dataset download, train/val/test splits and DataLoaders."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from fashion_classifier.config import resolve_path

CLASS_NAMES: list[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Fashion-MNIST pixel statistics
MEAN = 0.2860
STD = 0.3530


def get_transforms(train: bool) -> transforms.Compose:
    """Augment only the training data. Evaluation data gets the plain transform."""
    ops: list[Any] = []
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    return transforms.Compose(ops)


def build_datasets(data_cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Create train, validation and test datasets.

    The validation split uses the eval transform, so it is not augmented.
    """
    root = resolve_path(data_cfg["raw_dir"])
    root.mkdir(parents=True, exist_ok=True)

    train_aug = datasets.FashionMNIST(root, train=True, download=True, transform=get_transforms(True))
    train_plain = datasets.FashionMNIST(root, train=True, download=False, transform=get_transforms(False))
    test_ds = datasets.FashionMNIST(root, train=False, download=True, transform=get_transforms(False))

    n_total = len(train_aug)
    n_val = int(n_total * data_cfg["val_split"])
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n_total, generator=generator).tolist()
    val_idx, train_idx = permutation[:n_val], permutation[n_val:]

    return {
        "train": Subset(train_aug, train_idx),
        "val": Subset(train_plain, val_idx),
        "test": test_ds,
    }


def build_loaders(splits: dict[str, Any], data_cfg: dict[str, Any]) -> dict[str, DataLoader]:
    batch_size = data_cfg["batch_size"]
    workers = data_cfg["num_workers"]
    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(splits["train"], batch_size=batch_size, shuffle=True,
                            num_workers=workers, pin_memory=pin),
        "val": DataLoader(splits["val"], batch_size=batch_size, shuffle=False,
                          num_workers=workers, pin_memory=pin),
        "test": DataLoader(splits["test"], batch_size=batch_size, shuffle=False,
                           num_workers=workers, pin_memory=pin),
    }
