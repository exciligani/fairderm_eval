from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torchvision import models

BACKBONES = ("resnet50", "efficientnet_b4", "vit_b16")


def build_backbone(name: str, num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    if name == "resnet50":
        net = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return cast(nn.Module, net)
    if name == "efficientnet_b4":
        net = models.efficientnet_b4(weights="IMAGENET1K_V1" if pretrained else None)
        in_features = net.classifier[1].in_features
        net.classifier[1] = nn.Linear(in_features, num_classes)
        return cast(nn.Module, net)
    if name == "vit_b16":
        net = models.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
        return cast(nn.Module, net)
    raise ValueError(f"unknown backbone: {name}")


class TinyClassifier(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2, image_size: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x).flatten(1)
        out: torch.Tensor = self.head(z)
        return out
