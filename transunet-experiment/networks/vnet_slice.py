from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + self.proj(x))


class VNetSliceBaseline(nn.Module):
    """2D V-Net style baseline used for the local Synapse slice experiment."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.enc1 = ResidualBlock(1, 16)
        self.enc2 = ResidualBlock(16, 32)
        self.enc3 = ResidualBlock(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.bridge = ResidualBlock(64, 96)
        self.up3 = nn.ConvTranspose2d(96, 64, 2, stride=2)
        self.dec3 = ResidualBlock(96, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ResidualBlock(48, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bridge = self.bridge(e3)
        d3 = self.dec3(torch.cat([self.up3(bridge), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        return self.head(d2)


__all__ = ["ResidualBlock", "VNetSliceBaseline"]
