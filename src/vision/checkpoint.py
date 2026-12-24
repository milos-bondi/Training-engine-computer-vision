"""Atomic checkpoint persistence and training-state restoration utilities."""

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from vision.engine import Trainer


def save_checkpoint(state: dict[str, Any], path: Path | str) -> None:
    """Save training state and RNG states to disk using an atomic replacement.

    Args:
        state: Checkpoint fields to persist.
        path: Destination path for the checkpoint file.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(state)
    payload.setdefault("python_rng_state", random.getstate())
    payload.setdefault("numpy_rng_state", np.random.get_state())
    payload.setdefault("torch_rng_state", torch.get_rng_state())
    if torch.cuda.is_available():
        payload.setdefault("cuda_rng_state_all", torch.cuda.get_rng_state_all())

    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def resume(path: Path | str, trainer: "Trainer") -> dict[str, Any]:
    """Restore a trainer and random-number generators from a checkpoint.

    Args:
        path: Checkpoint file to load.
        trainer: Trainer whose model, optimizer, and scheduler are restored.

    Returns:
        The loaded checkpoint dictionary.
    """
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

    try:
        checkpoint = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint is corrupted or unreadable at '{ckpt_path}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint is corrupted at '{ckpt_path}': invalid format (expected a dict).")

    required_keys = {"model_state_dict", "optimizer_state_dict", "epoch"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise RuntimeError(f"Checkpoint is corrupted at '{ckpt_path}': missing keys {sorted(missing)}.")

    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if trainer.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    trainer.start_epoch = int(checkpoint["epoch"])
    trainer.best_metric = float(checkpoint.get("best_metric", float("-inf")))

    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        # PyTorch requires the RNG state tensor to reside on the CPU.
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng_state_all"]])

    return checkpoint
