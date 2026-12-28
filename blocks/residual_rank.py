"""Forward-only straight coordinate extension after fitting the bends.

Use the block's own inputs (one row per example) for fitting. The returned
sheet takes maps in encode and returns maps directly in decode. It leaves the
original fitted block and its reading directions unchanged.
"""

import torch

from .block import descend


class OnlineMoments:
    def __init__(self, decay=1.0):
        if not 0 < decay <= 1:
            raise ValueError("Expected exponential retention in (0,1]")
        self.decay = decay
        self.weight = 0.0
        self.mean = 0.0
        self.second = 0.0

    @torch.no_grad()
    def add(self, r):
        y = r.double()
        self.weight = self.weight * self.decay + len(y)
        self.mean = self.mean * self.decay + y.sum(0)
        self.second = self.second * self.decay + y.T @ y

    @torch.no_grad()
    def spectrum(self, normal):
        if not self.weight:
            raise ValueError("No residuals observed")
        m = self.mean / self.weight
        c = self.second / self.weight - m[:, None] * m
        u = torch.linalg.qr(normal.double(), mode="complete").Q[:, normal.size(1) :]
        s, v = torch.linalg.eigh(u.T @ c @ u)
        return s.flip(0), (u @ v.flip(1)).to(normal), (m @ u @ u.T).to(normal)


class Expanded:
    """A sheet g(t)+bias+u U^T. Only t affects hinge activations."""

    def __init__(self, block, axes, bias):
        self.M = block.M + axes.size(1)
        self.maps = block.maps
        self.b = block
        self.u = axes
        self.bias = bias

    def project(self, r):
        if self.u.size(1) == 0:
            return r
        return r - self.maps.mix(self.maps.mix(r, self.u), self.u.T)

    def encode(self, x):
        b = self.b
        x = x - self.maps.shape(self.bias)
        t = b.coordinates(x)
        for steps in b.schedule():
            y, on = b.decode(t)
            p = b.back(self.project(x - y), on)
            t = t + descend(
                lambda d, on=on: b.back(self.project(b.slope(d, on)), on), p, steps
            )
        if self.u.size(1) == 0:
            return t
        return torch.cat([t, self.maps.mix(x - b.decode(t)[0], self.u)], 1)

    def decode(self, t):
        y = self.b.decode(t[:, : self.b.M])[0] + self.maps.shape(self.bias)
        return y + self.maps.mix(t[:, self.b.M :], self.u.T) if self.u.size(1) else y


@torch.no_grad()
def residual_rank(block, x, *, extra=None, price=None, decay=1.0, batch=256):
    """Select straight coordinates by fixed budget or cost in squared local units.

    price="noise" uses twice the median residual eigenvalue. This estimates
    clean squared-error risk only if the bulk represents isotropic noise.
    The penalty for convolutional blocks is per channel per location.
    """
    if (extra is None) == (price is None):
        raise ValueError("Specify one of extra or price")
    stats = OnlineMoments(decay)
    for part in x.split(batch):
        a = block.split(part)
        r = a - block.decode(block.encode(a))[0]
        stats.add(block.maps.rows(r))
    s, basis, bias = stats.spectrum(block.normal)
    if extra is None:
        if price == "noise":
            price = 2 * s.median().clamp_min(0)
        if price < 0:
            raise ValueError("Negative dimension price")
        extra = int((s > price).sum())
    if not 0 <= extra <= len(s):
        raise ValueError("Requested dimension exceeds the available subspace")
    return Expanded(
        block, basis[:, :extra], bias if extra else torch.zeros_like(bias)
    ), s
