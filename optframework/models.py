"""Tiny models: at most 11,650 parameters on the 10-class benchmarks (the CNN on 32x32 RGB
inputs). The classifier head grows with the classes: on CIFAR-100 the MLP has 20,164 and the
CNN 16,060.

Four representative architectures spanning the families used in modern vision papers:
an MLP, a convolutional net, a residual net and a vision transformer. Every model uses
adaptive pooling so the parameter count is independent of the input resolution, which
keeps the same model comparable across datasets (CIFAR, MNIST, ...).
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["MODELS", "build_model", "count_parameters", "list_models"]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TinyMLP(nn.Module):
    """Pool to a small grid, then a two-layer perceptron."""

    def __init__(self, in_channels, num_classes, grid=6, hidden=96):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * grid * grid, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(self.pool(x))


class TinyCNN(nn.Module):
    """Two conv blocks + global average pooling."""

    def __init__(self, in_channels, num_classes, widths=(24, 48)):
        super().__init__()
        c1, c2 = widths
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c2, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class _BasicBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)


class MicroResNet(nn.Module):
    """A residual network shrunk to the parameter budget: stem + two basic blocks."""

    def __init__(self, in_channels, num_classes, channels=16, blocks=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[_BasicBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(channels, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class _TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    """A minimal vision transformer; inputs are resized to a fixed canonical grid so the
    number of patches (and therefore the parameter count) is constant across datasets."""

    def __init__(self, in_channels, num_classes, dim=16, depth=1, heads=2,
                 mlp_ratio=2, canonical=24, patch=8):
        super().__init__()
        self.resize = nn.AdaptiveAvgPool2d(canonical)
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
        n_patches = (canonical // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.blocks = nn.Sequential(*[_TransformerBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch_embed(self.resize(x))              # (B, dim, h, w)
        x = x.flatten(2).transpose(1, 2)                  # (B, n_patches, dim)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.norm(self.blocks(x))
        return self.head(x[:, 0])


MODELS = {
    "mlp": TinyMLP,
    "cnn": TinyCNN,
    "resnet": MicroResNet,
    "vit": TinyViT,
}


def build_model(name: str, in_channels: int, num_classes: int, image_size: int = 32) -> nn.Module:
    """Build a model by registry name. ``image_size`` is accepted for record-keeping; the
    models pool adaptively and do not depend on it."""
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name](in_channels=in_channels, num_classes=num_classes)


def list_models():
    return sorted(MODELS)
