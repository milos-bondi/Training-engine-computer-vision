import torch 
from torch import nn
from vision.config import TrainConfig


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU(inplace=True),
        )
        if pool:
            self.layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class SmallCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float):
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
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

        if isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight) 
            nn.init.zeros_(module.bias)

        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n

def build_model(cfg: TrainConfig) -> nn.Module:
    if cfg.model_name == "small_cnn": 
        model = SmallCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)
    else:
        raise ValueError("Invalid model name")

    return model.to(torch.device(cfg.device))