import torch

class ClassificationMeter:
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()
    def reset(self) -> None:
        self.total_loss: float = 0
        self.total_samples: int = 0
        self.confusion_matrix = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, y: torch.Tensor, loss: float) -> None:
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



