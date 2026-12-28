"""Residual CNN reference and shared comparison heads."""

import torch
from torch import nn


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, (k - 1) // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU()
    )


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


class Disc(nn.Module):
    def __init__(self, size, w=48):
        super().__init__()
        ls = []
        c = 3
        for i, k in enumerate([w, w, 2 * w, 2 * w, 4 * w, 4 * w]):
            s = 2 if i % 2 else 1
            if i == 0:
                s = size // 32
            ls.extend([nn.Conv2d(c, k, 3, s, 1), nn.LeakyReLU(0.2)])
            c = k
        self.layers = nn.Sequential(*ls, nn.Conv2d(c, 1, 4))

    def forward(self, x):
        return self.layers(x).flatten(1).float()


class Heads(nn.Module):
    def __init__(self, enc, *, pooled_only=False):
        super().__init__()
        self.global_head = nn.Sequential(
            nn.Linear(enc.global_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128, affine=False),
        )

        self.pooled_only = pooled_only
        if not pooled_only:
            # Preserve the pooled control's initial predictions and RNG stream.
            with torch.random.fork_rng(devices=[]):
                full = nn.Linear(256, 512, bias=False)
            with torch.no_grad():
                full.weight.zero_()
                full.weight[:, : enc.global_dim].copy_(self.global_head[0].weight)
            self.global_head[0] = full

    def forward(self, z):
        return self.global_head(z[:, : self.global_head[0].in_features]).float()


def legacy_gelu(module):
    """Only for reproducing the pre-ReLU papers and their checkpoints."""
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, nn.GELU())
        else:
            legacy_gelu(child)
    return module
