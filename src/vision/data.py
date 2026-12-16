import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from vision.config import TrainConfig

cifar_mean = (0.4913, 0.4822, 0.4465)
cifar_std = (0.2470, 0.2436, 0.2617)


def make_transforms(split: str, augment: bool = False):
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

    # 1. Generate indexes
    index_generator = torch.Generator().manual_seed(cfg.seed)
    indexes = torch.randperm(n=len(train), generator=index_generator).tolist()
    val_length = int(len(train) * cfg.val_split)
    val_indexes = indexes[:val_length]
    train_indexes = indexes[val_length:]

    # 2. Create and save train/validation sets
    train_subset = Subset(train, train_indexes)
    validation_subset = Subset(validation, val_indexes)

    # 3. Create test set
    test = datasets.CIFAR10(
        root=cfg.data_dir,
        train=False,
        transform=make_transforms(split="test"),
        download=True,
    )

    # 4. Create dataLoaders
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
