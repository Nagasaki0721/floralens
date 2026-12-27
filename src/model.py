"""Model definitions for the five-class flower classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class SimpleFlowerCNN(nn.Module):
    """A compact convolutional baseline built from scratch."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        features = self.features(input_tensor)
        features = self.pool(features)
        return self.classifier(features)


class FlowerResNet18(nn.Module):
    """ResNet18 with a dropout-protected flower classification head."""

    def __init__(
        self,
        num_classes: int = 5,
        dropout: float = 0.3,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.backbone(input_tensor)


def build_model(
    arch: str,
    num_classes: int,
    dropout: float = 0.3,
    pretrained: bool = False,
) -> nn.Module:
    """Build a model by name. Pretrained weights are used only at training time."""

    arch = arch.lower()
    if arch == "simple_cnn":
        return SimpleFlowerCNN(num_classes=num_classes, dropout=dropout)
    if arch == "resnet18":
        return FlowerResNet18(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
