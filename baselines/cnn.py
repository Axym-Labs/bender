"""Residual CNN reference."""

import torch
from torch import nn

from .layers import conv


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.activation = nn.ReLU()
        self.fn = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )
        nn.init.constant_(self.fn[-1].weight, 0.5)

    def forward(self, x):
        return self.activation(x + self.fn(x))


class Encoder(nn.Module):
    def __init__(self, size=32, w=64, spatial=2, extra=1, **kw):
        super().__init__()
        self.spatial = spatial
        self.global_dim = 256 - 16 * spatial
        h = 4 * w
        stem = [
            conv(3, w, 3, size // 32),
            conv(w, w, 3, 2),
            Res(w),
            *[Res(w) for _ in range(extra)],
            conv(w, 2 * w, 3, 2),
            Res(2 * w),
            *[Res(2 * w) for _ in range(extra)],
        ]
        self.first = nn.Sequential(*stem)
        self.body = nn.Sequential(
            conv(2 * w, h, 3, 2), Res(h), Res(h), *[Res(h) for _ in range(extra)]
        )
        self.values = nn.Conv2d(h, self.global_dim, 1)
        self.local = nn.Sequential(
            nn.Conv2d(2 * w, spatial, 4, 2, 1, bias=False),
            nn.BatchNorm2d(spatial, affine=False),
        )
        self.bn = nn.BatchNorm1d(self.global_dim, affine=False)

    def forward(self, x):
        early = self.first(x)
        h = self.body(early)
        v = self.values(h).mean((2, 3))
        g = self.bn(v.float())
        s = self.local(early).flatten(1)
        return torch.cat([g, s.float()], 1), early


class Decoder(nn.Module):
    def __init__(self, size=32, w=64, spatial=2, deep=True, **kw):
        super().__init__()
        self.d = 256 - 16 * spatial
        self.h = 4 * w
        self.project = nn.Linear(self.d, self.h * 16)
        self.start = conv(spatial, self.h, 1)
        layers = [nn.BatchNorm2d(self.h), nn.ReLU(), Res(self.h)]
        if deep:
            layers += [Res(self.h)]
        c = self.h
        for i, k in enumerate([2 * w, w, w // 2] + ([w // 2] if size == 64 else [])):
            layers.extend([nn.Upsample(scale_factor=2, mode="nearest"), conv(c, k)])
            if deep and i < 2:
                layers.append(Res(k))
            c = k
        self.out = nn.Sequential(*layers, nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, z):
        g = self.project(z[:, : self.d]).view(-1, self.h, 4, 4)
        l = self.start(
            z[:, self.d :]
            .reshape(len(z), -1, 4, 4)
            .contiguous(memory_format=torch.channels_last)
        )
        return self.out(g + l).float()
