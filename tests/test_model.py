"""Tests for model output shapes, train/eval behavior, and gradients."""

from pathlib import Path
import pytest
import torch
from torch import nn

from vision.config import TrainConfig
from vision.data import build_loaders
from vision.model import build_model, count_parameters


def _make_model_config(tmp_path: Path, batch_size: int = 8, dropout: float = 0.2) -> TrainConfig:
    """Create a small CPU configuration for model tests."""
    return TrainConfig(
        seed=42,
        device="cpu",
        num_workers=0,
        data_dir="data",
        output_dir=str(tmp_path),
        val_split=0.1,
        epochs=1,
        batch_size=batch_size,
        lr=1e-3,
        model_name="small_cnn",
        num_classes=10,
        dropout=dropout,
    )


def test_output_shape_train_and_single_eval(tmp_path: Path) -> None:
    """Check batched training and single-sample evaluation output shapes."""
    cfg = _make_model_config(tmp_path)
    model = build_model(cfg)

    # Standard training batch.
    model.train()
    x_batch = torch.randn(4, 3, 32, 32)
    out_batch = model(x_batch)
    assert out_batch.shape == (4, 10)

    # A single evaluation example must work with batch normalization.
    model.eval()
    x_single = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out_single = model(x_single)
    assert out_single.shape == (1, 10)


def test_train_eval_behavior_differs(tmp_path: Path) -> None:
    """Check train/eval mode behavior with dropout and batch normalization."""
    torch.manual_seed(42)
    cfg = _make_model_config(tmp_path, dropout=0.3)
    model = build_model(cfg)
    x = torch.randn(8, 3, 32, 32)

    model.train()
    out_train = model(x)

    model.eval()
    with torch.no_grad():
        out_eval_1 = model(x)
        out_eval_2 = model(x)

    # Dropout and batch normalization make training output differ from evaluation.
    assert not torch.equal(out_train, out_eval_1)
    # Repeated evaluation on the same input must be deterministic.
    assert torch.equal(out_eval_1, out_eval_2)


def test_gradients_are_finite_and_nonzero(tmp_path: Path) -> None:
    """Ensure all trainable parameters receive finite, nonzero gradients."""
    torch.manual_seed(42)
    cfg = _make_model_config(tmp_path)
    model = build_model(cfg)
    model.train()

    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))

    out = model(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()

    assert count_parameters(model) > 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient (NaN/Inf) for {name}"
            assert param.grad.abs().sum().item() > 0, f"Gradient is entirely zero for {name}"


def test_overfit_64_samples(tmp_path: Path) -> None:
    """Check the model can overfit a small fixed sample set."""
    torch.manual_seed(42)
    # Disable dropout to make this small overfit check easier to optimize.
    cfg = _make_model_config(tmp_path, batch_size=64, dropout=0.0)
    # Use the validation loader because it has no random augmentation.
    _, val_loader, _ = build_loaders(cfg)
    x_64, y_64 = next(iter(val_loader))

    model = build_model(cfg)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    for _ in range(60):
        optimizer.zero_grad()
        logits = model(x_64)
        loss = criterion(logits, y_64)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(x_64).argmax(dim=1)
        accuracy = (preds == y_64).float().mean().item()

    assert accuracy >= 0.95, f"Accuracy su 64 esempi troppo bassa: {accuracy:.2%}"
