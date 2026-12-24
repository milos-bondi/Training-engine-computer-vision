"""Command-line entry point for CIFAR-10 training and checkpoint evaluation."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from vision.checkpoint import resume
from vision.config import TrainConfig, load_config
from vision.data import build_loaders
from vision.engine import Trainer
from vision.model import build_model, count_parameters

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def _json_default(obj: object) -> object:
    """Convert tensors to JSON-compatible lists and reject unknown objects."""
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def build_optimizer(
    cfg: TrainConfig,
    model: nn.Module,
) -> AdamW | SGD:
    """Create the optimizer selected by the training configuration."""
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            params=model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    elif cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params=model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    else:
        raise ValueError(f"Invalid optimizer in config: {cfg.optimizer}")


def build_scheduler(
    cfg: TrainConfig,
    optimizer: torch.optim.Optimizer,
) -> CosineAnnealingLR | StepLR | None:
    """Create the configured learning-rate scheduler, if enabled."""
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer, T_max=cfg.epochs
        )
    elif cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer, step_size=max(1, cfg.epochs // 3), gamma=0.2
        )
    elif cfg.scheduler == "none":
        return None
    else:
        raise ValueError(f"Invalid scheduler in config: {cfg.scheduler}")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for training and evaluation."""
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
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate checkpoint on test set and analyze errors",
    )
    return parser.parse_args()


@torch.no_grad()
def collect_errors(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_errors: int = 10,
) -> list[dict[str, object]]:
    """Collect the highest-confidence misclassified samples from a loader."""
    model.eval()
    errors: list[dict[str, object]] = []
    sample_idx = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        confidences, preds = probs.max(dim=1)

        for i in range(x.size(0)):
            if preds[i] != y[i]:
                errors.append(
                    {
                        "index": sample_idx + i,
                        "true_label": CIFAR10_CLASSES[int(y[i])],
                        "pred_label": CIFAR10_CLASSES[int(preds[i])],
                        "confidence": round(float(confidences[i]), 4),
                    }
                )
        sample_idx += x.size(0)

    errors.sort(key=lambda e: float(e["confidence"]), reverse=True)
    return errors[:max_errors]


def run_training(
    config_path: str | Path,
    resume_path: str | Path | None = None,
) -> dict[str, object]:
    """Train a model, optionally resume it, and write a metrics summary."""
    cfg = load_config(config_path=config_path)

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    train_loader, val_loader, _ = build_loaders(cfg=cfg)
    model = build_model(cfg)

    optimizer = build_optimizer(cfg=cfg, model=model)
    scheduler = build_scheduler(cfg=cfg, optimizer=optimizer)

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

    if resume_path is not None:
        resume(path=resume_path, trainer=trainer)

    t0 = time.perf_counter()
    history = trainer.fit(
        train_loader=train_loader, val_loader=val_loader, epochs=cfg.epochs
    )
    duration_sec = time.perf_counter() - t0
    num_parameters = count_parameters(model=model)
    best_metric = trainer.best_metric

    summary: dict[str, object] = {
        "duration_sec": round(duration_sec, 2),
        "num_parameters": num_parameters,
        "best_val_macro_f1": round(best_metric, 4),
        "history": history,
    }

    metrics_path = Path(cfg.output_dir) / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    return summary


def run_evaluation(
    config_path: str | Path,
    resume_path: str | Path | None,
    max_errors: int = 10,
) -> dict[str, object]:
    """Evaluate a checkpoint on CIFAR-10 test data and save its results."""
    if resume_path is None:
        raise ValueError("--eval-only requires --resume <path_to_checkpoint>")

    cfg = load_config(config_path=config_path)
    _, _, test_loader = build_loaders(cfg=cfg)
    model = build_model(cfg)
    optimizer = build_optimizer(cfg=cfg, model=model)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device(cfg.device),
        num_classes=cfg.num_classes,
    )
    resume(path=resume_path, trainer=trainer)

    test_metrics = trainer.validate(test_loader)
    top_errors = collect_errors(
        model=trainer.model,
        loader=test_loader,
        device=trainer.device,
        max_errors=max_errors,
    )

    eval_summary: dict[str, object] = {
        "checkpoint": str(resume_path),
        "test_loss": round(float(test_metrics["loss"]), 4),
        "test_accuracy": round(float(test_metrics["accuracy"]), 4),
        "test_macro_f1": round(float(test_metrics["macro_f1"]), 4),
        "confusion_matrix": test_metrics["confusion_matrix"],
        "top_errors": top_errors,
    }

    eval_path = Path(cfg.output_dir) / "test_eval.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, default=_json_default)

    print(
        f"Test Loss: {eval_summary['test_loss']:.4f} | "
        f"Test Acc: {eval_summary['test_accuracy']:.2%} | "
        f"Test Macro-F1: {eval_summary['test_macro_f1']:.4f}"
    )
    print("\nTop misclassified samples (highest confidence):")
    for err in top_errors:
        print(
            f"  idx={err['index']:4d} | true={err['true_label']:<10s} | "
            f"pred={err['pred_label']:<10s} | conf={err['confidence']:.2%}"
        )

    return eval_summary


def main() -> None:
    """Dispatch to training or evaluation based on the command-line options."""
    args = parse_args()
    if args.eval_only:
        run_evaluation(config_path=args.config, resume_path=args.resume)
    else:
        summary = run_training(config_path=args.config, resume_path=args.resume)
        print(
            f"Done in {summary['duration_sec']}s | "
            f"Params: {summary['num_parameters']} | "
            f"Best Val Macro-F1: {summary['best_val_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
