"""Compute per-channel mean and standard deviation for the training split."""

from vision.config import load_config
import torch
from torchvision import transforms, datasets
from torch.utils.data import Subset

cfg = load_config("configs/baseline.yaml")

g = torch.Generator().manual_seed(cfg.seed)


train = datasets.CIFAR10(root=cfg.data_dir, train=True, transform=transforms.ToTensor(), download=True)

indexes = torch.randperm(n=len(train), generator=g).tolist()
val_length = int(len(train) * cfg.val_split)
train_indexes = indexes[val_length:]

train_subset = Subset(dataset=train, indices=train_indexes)

imgs = torch.stack([img for img, _ in train_subset])  # shape: [45000, 3, 32, 32]

mean = imgs.mean(dim=(0, 2, 3))
std = imgs.std(dim=(0, 2, 3))

print (mean, std)
