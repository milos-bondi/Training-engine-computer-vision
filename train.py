import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vision.checkpoint import resume
from vision.config import load_config
from vision.data import build_loaders
from vision.engine import Trainer
from vision.model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )

    return parser.parse_args()


def run_training(
    config_path: Path, resume_path: Path | None
) -> tuple[list[dict[str, object]], Trainer]:
    cfg = load_config(config_path=config_path)

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    train_loader, val_loader, _ = build_loaders(cfg=cfg)
    model = build_model(cfg)

    optimizer = torch.optim.AdamW(
        params=model.parameters(), lr=cfg.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device(cfg.device),
        num_classes=cfg.num_classes,
        scheduler=scheduler,
        checkpoint_dir=Path(cfg.output_dir) / "checkpoints",
        seed=cfg.seed,
    )

    if resume_path:
        resume(path=resume_path, trainer=trainer)

    history = trainer.fit(
        train_loader=train_loader, val_loader=val_loader, epochs=cfg.epochs
    )
    return (history, trainer)


def main():
    args = parse_args()
    _, _ = run_training(config_path=args.config, resume_path=args.resume)


if __name__ == "__main__":
    main()
