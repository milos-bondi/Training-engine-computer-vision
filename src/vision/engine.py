"""Training and validation loop with metrics and optional checkpointing."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from vision.checkpoint import save_checkpoint
from vision.metrics import ClassificationMeter


class Trainer:
    """Coordinate model optimization, validation, scheduling, and checkpoints."""
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        num_classes: int,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        scheduler_step_on: str = "epoch",
        checkpoint_dir: Path | str | None = None,
        seed: int = 7,
    ) -> None:
        """Initialize the trainer and its optional scheduler/checkpoint settings."""
        if scheduler_step_on not in ("epoch", "batch"):
            raise ValueError("scheduler_step_on must be either 'epoch' or 'batch'")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.num_classes = num_classes
        self.scheduler = scheduler
        self.scheduler_step_on = scheduler_step_on
        self.start_epoch: int = 0
        self.best_metric: float = float("-inf")
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else None
        )
        self.seed = seed

    def train_epoch(self, loader: DataLoader) -> dict[str, object]:
        """Run one optimization pass over the training loader."""
        self.model.train()
        meter = ClassificationMeter(num_classes=self.num_classes)
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(x)

            loss = self.criterion(logits, y)
            loss.backward()

            self.optimizer.step()

            if self.scheduler is not None and self.scheduler_step_on == "batch":
                self.scheduler.step()

            meter.update(logits=logits, y=y, loss=loss.item())

        metrics = meter.compute()
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, object]:
        """Evaluate the model and return aggregated classification metrics."""
        self.model.eval()
        meter = ClassificationMeter(num_classes=self.num_classes)
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            logits = self.model(x)
            loss = self.criterion(logits, y)

            meter.update(logits=logits, y=y, loss=loss.item())

        return meter.compute()

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader, epochs: int
    ) -> list[dict[str, object]]:
        """Train through the requested epoch count and return epoch history.

        Training starts at ``start_epoch``, which supports checkpoint resumption.
        """
        history: list[dict[str, object]] = []
        for epoch in range(self.start_epoch, epochs):
            torch.manual_seed(self.seed + epoch)
            sampler_gen = getattr(train_loader.sampler, "generator", None)
            if sampler_gen is not None:
                sampler_gen.manual_seed(self.seed + epoch)

            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            if self.scheduler is not None and self.scheduler_step_on == "epoch":
                self.scheduler.step()

            if self.checkpoint_dir is not None:
                val_f1 = float(val_metrics["macro_f1"])
                is_best = val_f1 > self.best_metric
                if is_best:
                    self.best_metric = val_f1

                state = {
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict()
                    if self.scheduler is not None
                    else None,
                    "best_metric": self.best_metric,
                }
                save_checkpoint(state, self.checkpoint_dir / "last.pt")
                if is_best:
                    save_checkpoint(state, self.checkpoint_dir / "best.pt")

            entry = {
                "epoch": epoch + 1,
                "lr": train_metrics["lr"],
                "train": train_metrics,
                "val": val_metrics,
            }

            history.append(entry)

            tr = entry["train"]
            va = entry["val"]
            print(
                f"Epoch {entry['epoch']:02d} | LR: {entry['lr']:.6f} | "
                f"Train Loss: {tr['loss']:.4f}, Acc: {tr['accuracy']:.2%}, F1: {tr['macro_f1']:.4f} | "
                f"Val Loss: {va['loss']:.4f}, Acc: {va['accuracy']:.2%}, F1: {va['macro_f1']:.4f}"
            )

        return history
