"""CIFAR-10 transforms, deterministic dataset splits, and data loaders."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from vision.config import TrainConfig

cifar_mean = (0.4913, 0.4822, 0.4465)
cifar_std = (0.2470, 0.2436, 0.2617)


def make_transforms(split: str, augment: bool = False):
    """Build the transform pipeline for a dataset split.

    Augmentation is applied only to the training split when enabled.
    """
    split_sets = ("train", "test", "val")
    ops = []

    if split not in split_sets:
        raise ValueError("invalid split")

    if split == "train" and augment:
        ops.extend(
            [
                transforms.RandomCrop(size=32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )

    ops.extend(
        [transforms.ToTensor(), transforms.Normalize(mean=cifar_mean, std=cifar_std)]
    )

    return transforms.Compose(ops)


def build_loaders(cfg: TrainConfig):
    """Create reproducible train, validation, and test data loaders."""
    use_persistent: bool = cfg.num_workers > 0

    train = datasets.CIFAR10(
        root=cfg.data_dir,
        train=True,
        transform=make_transforms(split="train", augment=cfg.augment),
        download=True,
    )
    validation = datasets.CIFAR10(
        root=cfg.data_dir,
        train=True,
        transform=make_transforms(split="val"),
        download=True,
    )

    # Generate a seeded split of the official training set.
    index_generator = torch.Generator().manual_seed(cfg.seed)
    indexes = torch.randperm(n=len(train), generator=index_generator).tolist()
    val_length = int(len(train) * cfg.val_split)
    val_indexes = indexes[:val_length]
    train_indexes = indexes[val_length:]

    # Apply split-specific transforms to the training and validation subsets.
    train_subset = Subset(train, train_indexes)
    validation_subset = Subset(validation, val_indexes)

    # Use the official held-out test set for final evaluation.
    test = datasets.CIFAR10(
        root=cfg.data_dir,
        train=False,
        transform=make_transforms(split="test"),
        download=True,
    )

    # Configure loaders, including deterministic training shuffling.
    shuffle_generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        dataset=train_subset,
        shuffle=True,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=use_persistent,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        dataset=validation_subset,
        shuffle=False,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        dataset=test,
        shuffle=False,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=use_persistent,
    )

    return (train_loader, val_loader, test_loader)
