"""Augmentations shared by the image objectives."""

import torch
from torch.nn import functional as F


def crop(x, small=0.48):
    n, _c, s, _ = x.shape
    u = torch.rand(n, 4, 1, 1, device=x.device)
    scale = small + (1 - small) * u[:, 0]
    q = (torch.arange(s, device=x.device) + 0.5) * (2 / s) - 1
    a = scale * q.view(1, 1, s) * torch.where(u[:, 1] < 0.5, -1.0, 1.0) + (
        1 - scale
    ) * (2 * u[:, 2] - 1)
    b = scale * q.view(1, s, 1) + (1 - scale) * (2 * u[:, 3] - 1)
    return F.grid_sample(
        x,
        torch.stack(torch.broadcast_tensors(a, b), -1),
        align_corners=False,
        padding_mode="reflection",
    )


def jitter(x):
    u = torch.rand(len(x), 7, 1, 1, device=x.device)
    gray = x.mean(1, keepdim=True)
    s = (u[:, 0:1] > 0.2) * (0.35 + 1.3 * u[:, 1:2])
    return (
        (gray + s * (x - gray)) * (0.6 + 0.8 * u[:, 2:3])
        + (u[:, 3:6] - 0.5) * 1.3
        + (u[:, 6:] - 0.5) * 1.1
    ).clamp(-2, 2)


def randomview(x):
    flip = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


def translate(x):
    n, _c, s, _ = x.shape
    p = s // 8
    xp = F.pad(x, (p,) * 4, mode="reflect").permute(0, 2, 3, 1)
    shifts = torch.randint(2 * p + 1, (2, n, 1, 1), device=x.device)
    q = torch.arange(s, device=x.device)
    return xp[
        torch.arange(n, device=x.device)[:, None, None],
        q[None, :, None] + shifts[0],
        q + shifts[1],
    ].permute(0, 3, 1, 2)


def color_views(q):
    """Two augmented views of color images already in [-2, 2]."""
    return translate(randomview(q)), jitter(crop(q, 0.38))


def views(x):
    """Take NCHW inputs in [0,1] and keep the range and dimensions."""
    if x.size(1) == 1:
        return translate(x), translate(x)
    a, b = color_views(x.float() * 4 - 2)
    return (a + 2) / 4, (b + 2) / 4


def flat_views(x):
    return tuple(v.flatten(1) for v in views(x.reshape(len(x), -1, 32, 32)))
