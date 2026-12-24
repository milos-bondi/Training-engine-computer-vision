"""Tests for data splitting, transforms, batches, and configuration loading."""

from pathlib import Path
import pytest
import torch

from vision.config import TrainConfig, load_config
from vision.data import build_loaders
import yaml


def _make_test_config(tmp_path: Path, seed: int = 42) -> TrainConfig:
    """Create a small CPU configuration for data-loader tests."""
    return TrainConfig(
        seed=seed,
        device="cpu",
        num_workers=0,
        data_dir="data",
        output_dir=str(tmp_path),
        val_split=0.1,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        model_name="small_cnn",
        num_classes= 10,
        dropout= 0.2,
    )


def test_split_reproducibility(tmp_path: Path) -> None:
    """Verify that split indices are stable for a given seed."""
    cfg1 = _make_test_config(tmp_path / "run1", seed=42)
    cfg2 = _make_test_config(tmp_path / "run2", seed=42)
    cfg3 = _make_test_config(tmp_path / "run3", seed=99)

    train1, val1, _ = build_loaders(cfg1)
    train2, val2, _ = build_loaders(cfg2)
    train3, val3, _ = build_loaders(cfg3)

    # The same seed must produce identical split indices.
    assert train1.dataset.indices == train2.dataset.indices
    assert val1.dataset.indices == val2.dataset.indices

    # A different seed must produce different split indices.
    assert train1.dataset.indices != train3.dataset.indices
    assert val1.dataset.indices != val3.dataset.indices


def test_val_is_deterministic(tmp_path: Path) -> None:
    """Verify repeated access returns the same validation sample."""
    cfg = _make_test_config(tmp_path=tmp_path/"run", seed=42)
    _, val, _ = build_loaders(cfg)

    img1, label1 = val.dataset[0]
    img2, label2 = val.dataset[0]

    assert label1 == label2
    assert torch.equal(img1, img2)


def test_batch_shape_dtype_and_labels(tmp_path):
    """Check image and label shapes, dtypes, and label range."""
    cfg = _make_test_config(tmp_path=tmp_path/"run", seed=42)
    train_loader, _, _ = build_loaders(cfg)

    images, labels = next(iter(train_loader))

    assert images.shape == (cfg.batch_size, 3, 32, 32)
    assert images.dtype == torch.float32
    assert labels.shape == (cfg.batch_size,)
    assert labels.dtype == torch.int64
    assert labels.min() >= 0 and labels.max() <= 9

def test_config_validation_and_loading(tmp_path: Path) -> None:
    """Check invalid values and YAML configuration resolution."""
    # Invalid configuration values must raise ValueError.
    with pytest.raises(ValueError):
        TrainConfig(
            seed=42,
            device="cpu",
            num_workers=0,
            data_dir="data",
            output_dir=str(tmp_path),
            val_split=0.1,
            epochs=1,
            batch_size=8,
            lr=-0.01,  # Negative learning rates are invalid.
            model_name="small_cnn",
            num_classes= 10,
            dropout= 0.2,
        )

    with pytest.raises(ValueError):
        TrainConfig(
            seed=42,
            device="invalid_device",  # Unsupported device name.
            num_workers=0,
            data_dir="data",
            output_dir=str(tmp_path),
            val_split=0.1,
            epochs=1,
            batch_size=8,
            lr=1e-3,
            model_name="small_cnn",
            num_classes= 10,
            dropout= 0.2,
        )

    with pytest.raises(ValueError):
        TrainConfig(
            seed=42,
            device="cpu",
            num_workers=0,
            data_dir="data",
            output_dir=str(tmp_path),
            val_split=1.2,  # Validation fraction must be between zero and one.
            epochs=1,
            batch_size=8,
            lr=1e-3,
            model_name="small_cnn",
            num_classes= 10,
            dropout= 0.2,
        )

    # Loading resolves the device and writes the effective configuration.
    out_dir = tmp_path / "run_out"
    raw_cfg = {
            "seed": 123,
            "device": "auto",
            "num_workers": 0,
            "data_dir": "data",
            "output_dir": str(out_dir),
            "val_split": 0.1,
            "epochs": 2,
            "batch_size": 16,
            "lr": 0.001,
            "model_name": "small_cnn",
            "num_classes": 10,
            "dropout": 0.2,
        }
    yaml_path = tmp_path / "test_config.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw_cfg, f)

    cfg = load_config(yaml_path)
    resolved_file = out_dir / "resolved_config.yaml"

    assert cfg.seed == 123
    assert cfg.device in ("cuda", "mps", "cpu")
    assert resolved_file.exists()
