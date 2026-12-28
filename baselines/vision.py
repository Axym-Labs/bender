"""Small hierarchical ViT image autoencoder. The bottleneck stores exactly 256 values."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class Block(nn.Module):
    """Pre-normalized multi-head self-attention and 4x feedforward layer."""

    def __init__(self, d):
        super().__init__()
        self.condition_only = False
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d)
        )

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(n, t, 3, d // 64, 64).permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v)
        conditioned = x + self.proj(h.transpose(1, 2).reshape(n, t, d))
        # Same attention, normalization and hidden width. Only the direct shift changes.
        return (x if self.condition_only else conditioned) + self.ffn(conditioned)


class Stage(nn.Module):
    def __init__(self, d, side, depth):
        super().__init__()
        self.positions = nn.Parameter(0.02 * torch.randn(1, side**2, d))
        self.transformer = nn.Sequential(
            *(Block(d) for _ in range(depth)), nn.LayerNorm(d)
        )

    def forward(self, x):
        n, c, h, w = x.shape
        z = x.flatten(2).transpose(1, 2)
        y = self.transformer(z + self.positions.to(z.dtype))
        return y.transpose(1, 2).reshape(n, c, h, w)


class Encoder(nn.Module):
    """Overlapping 3x3 patches → 8x8 tokens → 4x4 tokens → global and spatial code."""

    def __init__(self, size=32, spatial=2, **_):
        super().__init__()
        self.spatial = spatial
        self.global_dim = 256 - 16 * spatial
        self.stem = nn.Sequential(
            conv(3, 64, size // 32),
            conv(64, 128, 2),
            conv(128, 192, 2),
            Stage(192, 8, 2),
        )
        self.body = nn.Sequential(conv(192, 256, 2), Stage(256, 4, 3))
        self.values = nn.Sequential(
            nn.Linear(256, self.global_dim, bias=False),
            nn.BatchNorm1d(self.global_dim, affine=False),
        )
        self.grid = nn.Sequential(
            nn.Conv2d(192, spatial, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(spatial, affine=False),
        )

    def forward(self, x):
        h = self.stem(x)
        g = self.values(self.body(h).mean((2, 3)))
        s = self.grid(h).flatten(1)
        return torch.cat([g, s], 1).float(), h


class Decoder(nn.Module):
    """The inverse resolution schedule with nearest-neighbor resize and shared RGB prediction."""

    def __init__(self, size=32, spatial=2, **_):
        super().__init__()
        self.d = 256 - 16 * spatial
        self.project = nn.Linear(self.d, 256 * 16)
        self.local = conv(spatial, 256, kernel=1)
        layers = [
            nn.BatchNorm2d(256),
            Stage(256, 4, 3),
            nn.Upsample(scale_factor=2, mode="nearest"),
            conv(256, 192),
            Stage(192, 8, 2),
        ]
        d = 192
        for c in [128, 64] if size == 32 else [128, 64, 32]:
            layers.extend(
                [nn.Upsample(scale_factor=2, mode="nearest"), conv(d, c), conv(c, c)]
            )
            d = c
        self.out = nn.Sequential(*layers, nn.Conv2d(d, 3, 3, padding=1))

    def forward(self, z):
        x = self.project(z[:, : self.d]).reshape(len(z), 256, 4, 4)
        s = self.local(
            z[:, self.d :]
            .reshape(len(z), -1, 4, 4)
            .contiguous(memory_format=torch.channels_last)
        )
        return self.out((x + s).contiguous(memory_format=torch.channels_last)).float()
