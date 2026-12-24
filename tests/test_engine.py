"""Tests for classification metrics and trainer behavior."""

from vision.metrics import ClassificationMeter
import torch
from torch.utils.data import DataLoader, TensorDataset
from vision.model import SmallCNN
from torch import nn
from vision.engine import Trainer


def test_classification_meter_known_predictions():
    """Check metric calculations against a small known confusion matrix."""
    meter = ClassificationMeter(num_classes=3)

    # First batch.
    y1 = torch.tensor([0, 1])
    logits1 = torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    loss1 = 1.0
    meter.update(logits=logits1, y=y1, loss=loss1)

    # Second batch.
    y2 = torch.tensor([2])
    logits2 = torch.tensor([[0.0, 0.0, 10.0]])
    loss2 = 4.0
    meter.update(logits=logits2, y=y2, loss=loss2)

    res = meter.compute()

    assert abs(res["loss"] - 2.0) < 1e-6
    assert abs(res["accuracy"] - 2 / 3) < 1e-6
    assert res["confusion_matrix"][0, 0] == 1
    assert res["confusion_matrix"][1, 2] == 1
    assert res["confusion_matrix"][2, 2] == 1
    assert abs(res["macro_f1"] - 5 / 9) < 1e-6


def test_trainer_fit_synthetic_dataset():
    """Verify that fitting updates model weights and records each epoch."""
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    dataset = TensorDataset(x, y)
    train_loader = DataLoader(dataset=dataset, batch_size=8)
    val_loader = train_loader

    model = SmallCNN(num_classes=10, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    w_before = model.classifier[-1].weight.detach().clone()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        num_classes=10,
    )
    history = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=2)

    for element in history:
        assert set(element.keys()) == {"epoch", "train", "val", "lr"}

    assert not torch.equal(w_before, model.classifier[-1].weight)
    assert len(history) == 2


def test_scheduler_step_timing() -> None:
    """Check scheduler stepping at either epoch or batch frequency."""
    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)  # Two batches per epoch.
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cpu")

    # Epoch scheduling changes the learning rate only after an epoch completes.
    model_epoch = nn.Linear(4, 2)
    opt_epoch = torch.optim.SGD(model_epoch.parameters(), lr=0.1)
    sched_epoch = torch.optim.lr_scheduler.StepLR(opt_epoch, step_size=1, gamma=0.5)
    trainer_epoch = Trainer(
        model=model_epoch,
        optimizer=opt_epoch,
        criterion=criterion,
        device=device,
        num_classes=2,
        scheduler=sched_epoch,
        scheduler_step_on="epoch",
    )

    trainer_epoch.train_epoch(loader)
    assert abs(opt_epoch.param_groups[0]["lr"] - 0.1) < 1e-6

    trainer_epoch.fit(loader, loader, epochs=1)
    assert abs(opt_epoch.param_groups[0]["lr"] - 0.05) < 1e-6

    # Batch scheduling changes the learning rate after each training batch.
    model_batch = nn.Linear(4, 2)
    opt_batch = torch.optim.SGD(model_batch.parameters(), lr=0.1)
    sched_batch = torch.optim.lr_scheduler.StepLR(opt_batch, step_size=1, gamma=0.5)
    trainer_batch = Trainer(
        model=model_batch,
        optimizer=opt_batch,
        criterion=criterion,
        device=device,
        num_classes=2,
        scheduler=sched_batch,
        scheduler_step_on="batch",
    )

    trainer_batch.train_epoch(loader)
    assert abs(opt_batch.param_groups[0]["lr"] - 0.025) < 1e-6
