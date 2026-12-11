import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from vision.engine import Trainer


def save_checkpoint(state: dict[str, Any], path: Path | str) -> None:
    """Salva lo stato completo del training su disco in modo atomico."""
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
    """Carica un checkpoint e ripristina modello, optimizer, scheduler, epoca e RNG."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint non trovato: '{ckpt_path}'")

    try:
        checkpoint = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint corrotto o illeggibile in '{ckpt_path}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint corrotto in '{ckpt_path}': formato non valido (atteso dict).")

    required_keys = {"model_state_dict", "optimizer_state_dict", "epoch"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise RuntimeError(f"Checkpoint corrotto in '{ckpt_path}': chiavi mancanti {sorted(missing)}.")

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
        # torch.set_rng_state richiede sempre un ByteTensor su CPU
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng_state_all"]])

    return checkpoint