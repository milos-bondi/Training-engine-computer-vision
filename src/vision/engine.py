import torch
from torch import nn
from vision.metrics import ClassificationMeter
from torch.utils.data import DataLoader

class Trainer:
    def __init__(self, 
                 model: nn.Module, 
                 optimizer: torch.optim.Optimizer, 
                 criterion: nn.Module,
                 device: torch.device,
                 num_classes: int,
                 scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
                 scheduler_step_on: str = "epoch",
                 ):
        if scheduler_step_on not in ("epoch", "batch"): 
            raise ValueError("scheduler_stpe_on must be either epoch or batch")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.num_classes = num_classes
        self.scheduler = scheduler
        self.scheduler_step_on = scheduler_step_on

    def train_epoch(self, loader: DataLoader) -> dict[str, object]:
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

            if self.scheduler and (self.scheduler_step_on == "batch"):
                self.scheduler.step()

            meter.update(logits=logits, y= y, loss= loss.item())

        metrics = meter.compute()
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, object]:
        self.model.eval()
        meter = ClassificationMeter(num_classes=self.num_classes)
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)

            logits = self.model(x)
            loss = self.criterion(logits, y)

            meter.update(logits=logits, y= y, loss= loss.item())

        return meter.compute()

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int) -> list[dict[str, object]]:
        history: list = []
        for epoch in range(epochs):
            train_meter = self.train_epoch(train_loader)
            val_meter = self.validate(val_loader)

            if self.scheduler and (self.scheduler_step_on == "epoch"):
                self.scheduler.step()

            history.append({"epoch": epoch + 1, "train": train_meter, "val": val_meter})

        return history


            
        