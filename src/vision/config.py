"""Configuration schema, validation, and YAML loading for training runs."""

from dataclasses import dataclass, asdict
import yaml
from pathlib import Path
import torch


@dataclass
class TrainConfig:
    """Validated settings that control data loading, modeling, and training."""
    seed: int
    device: str
    num_workers: int
    data_dir: str
    output_dir: str
    val_split: float
    epochs: int
    batch_size: int
    lr: float
    model_name: str
    num_classes: int
    dropout: float
    augment: bool = False
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    momentum: float = 0.9
    scheduler: str = "cosine"

    def __post_init__(self):
        """Validate values and resolve the automatic device selection."""
        if self.seed < 0:
            raise ValueError("Choose a valid seed")
        if self.lr <= 0:
            raise ValueError("Learning rate must be positive")
        if self.num_workers < 0:
            raise ValueError("Num workers must be positive integer")
        if not (0 < self.val_split < 1):
            raise ValueError("Invalid validation split")
        if not (0 <= self.dropout < 1):
            raise ValueError("Invalid dropout ratio")
        if self.epochs < 1:
            raise ValueError("At least 1 epoch is required")
        if self.batch_size < 1:
            raise ValueError("Choose a valid batch size")
        if self.device not in ["auto", "mps", "cuda", "cpu"]:
            raise ValueError("Invalid device")
        if self.num_classes < 2:
            raise ValueError("invalid target number of classes, must be at least 2")
        if self.model_name not in ["small_cnn", "mlp", "resnet"]:
            raise ValueError("Invalid model name")
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        if self.optimizer not in ["adamw", "sgd"]:
            raise ValueError("invalid optimizer")
        if self.scheduler not in ["cosine", "step", "none"]:
            raise ValueError("invalid scheduler")


def load_config(config_path: str | Path):
    """Load a YAML configuration and write its resolved values to the output.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated :class:`TrainConfig` instance.
    """
    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    cfg = TrainConfig(**data)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = output_dir / "resolved_config.yaml"
    with open(resolved_path, "w", encoding="utf-8") as out_file:
        yaml.safe_dump(asdict(cfg), out_file, sort_keys=False)

    return cfg
