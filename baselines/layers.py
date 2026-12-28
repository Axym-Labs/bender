"""Shared layers for the residual CNN and the multiscale vision transformer."""

import torch
from torch import nn


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, (k - 1) // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU()
    )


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
