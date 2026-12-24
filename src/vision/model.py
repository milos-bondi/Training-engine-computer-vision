"""Small convolutional network definitions and model helper functions."""

import torch 
from torch import nn
from vision.config import TrainConfig


class ConvBlock(nn.Module):
    """Convolution, batch normalization, ReLU, and optional max pooling."""

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        """Build a convolutional block with the requested channel sizes."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(inplace=True),
        )
        if pool:
            self.layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to an image batch."""
        return self.layers(x)

class SmallCNN(nn.Module):
    """Three-stage CNN classifier designed for small RGB images."""

    def __init__(self, num_classes: int, dropout: float):
        """Initialize the feature extractor and classification head."""
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels=3, out_channels=32),
            ConvBlock(in_channels=32, out_channels=64),
            ConvBlock(in_channels=64, out_channels=128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )


        self.apply(self._init_weights)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for an input image batch."""
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _init_weights(self, module: nn.Module):
        """Initialize convolutional, normalization, and linear layers."""
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

        if isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight) 
            nn.init.zeros_(module.bias)

        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters in a model."""
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n

def build_model(cfg: TrainConfig) -> nn.Module:
    """Build the configured model and move it to the selected device."""
    if cfg.model_name == "small_cnn": 
        model = SmallCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)
    else:
        raise ValueError("Invalid model name")

    return model.to(torch.device(cfg.device))
