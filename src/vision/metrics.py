"""Streaming classification loss, accuracy, macro-F1, and confusion metrics."""

import torch

class ClassificationMeter:
    """Accumulate predictions and compute common multiclass metrics."""

    def __init__(self, num_classes: int):
        """Create a meter for the specified number of classes."""
        self.num_classes = num_classes
        self.reset()
    def reset(self) -> None:
        """Clear accumulated loss, sample count, and confusion matrix."""
        self.total_loss: float = 0
        self.total_samples: int = 0
        self.confusion_matrix = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, y: torch.Tensor, loss: float) -> None:
        """Add one batch of logits, targets, and mean batch loss."""
        preds = logits.argmax(dim=1).detach().cpu()
        targets = y.detach().cpu()

        batch_size = targets.size(0)
        self.total_loss += float(loss) * batch_size
        self.total_samples += batch_size

        indices = targets * self.num_classes + preds

        self.confusion_matrix += torch.bincount(
            indices, 
            minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes
            )

    def compute(self) -> dict[str, object]:
        """Return average loss, accuracy, macro-F1, and a confusion matrix."""
        if self.total_samples <= 0:
            raise RuntimeError("cannot compute metrics with 0 samples")
        cm = self.confusion_matrix.float()

        avg_loss = self.total_loss/self.total_samples
        accuracy = (cm.diag().sum() / self.total_samples).item()

        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        denom = 2 * tp + fp + fn
        f1_per_class = torch.where(denom > 0, (2 * tp) / denom, torch.zeros_like(denom))
        macro_f1 = f1_per_class.mean().item()

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "confusion_matrix": self.confusion_matrix.clone(),
        }

