"""Sheet priors for the gradient fit. Refresh empirical statistics once per epoch."""

from dataclasses import dataclass

import torch

from blocks.block import Block, gram, root

MODES = ("both", "offset", "bend", "none")


@dataclass
class SheetPrior:
    block: Block
    mean: torch.Tensor
    inverse_metric: torch.Tensor | None
    offset_weight: torch.Tensor
    positions: torch.Tensor
    line: torch.Tensor | None
    bend_weight: torch.Tensor

    def offset(self):
        """One observation pulling each crease toward the center in Block.measure units."""
        b = self.block
        if self.inverse_metric is None:
            return self.mean.new_zeros(())
        # For t'=(t-m)A, the normal becomes A^-1 N at each kernel location.
        # Divide by its length so that rescaling a ReLU cannot hide the prior.
        n = b.N
        scale2 = (n * (self.inverse_metric @ n)).sum((0, 1))
        c = b.c - (self.mean @ n).sum(0)
        return self.offset_weight * (c.square() / scale2.clamp_min(1e-20)).sum()

    def bend(self, positions, delta):
        """Fixed-active-set derivative of the departure from the local affine fit."""
        b = self.block
        with torch.no_grad():
            on = b.activations(positions)[1]
        change = b.slope(delta, on) - b.maps.mix(delta, self.line)
        return self.bend_weight * change.square().sum() / len(delta)

    def loss(self, batch, rng):
        value = self.offset()
        if self.line is not None:
            t = self.positions
            i, j = torch.randint(len(t), (2, batch), device=t.device, generator=rng)
            # Sample entire maps, preserving correlations across spatial locations.
            value = value + self.bend(t[i], t[j] - t.mean(0))
        return value


@torch.no_grad()
def calibrate(block, x, t, total, pixel_energy, offset, bend, rng):
    """Match the forward local objectives using a sample of the current positions.

    The affine slope and the unexplained fraction are from separate regressions.
    The latter uses all unpenalized features, including the hinges. Neither fit
    changes the learned weights. Energies convert each local SSE to pixel units.
    """
    m = block.maps
    n = len(t)
    h = gram_features = cross = cov = sy = residual = energy = 0
    mean = m.rows(t).mean(0)
    center = m.rows(x).mean(0)
    for a, u in block.chunks(x, t):
        y = m.rows(a)
        if offset:
            pred, on = block.decode(u)
            residual += (pred - a).square().sum(dtype=torch.double)
            # E[J^T e e^T J] = J^T J for white output probes. Pool by channel.
            e = torch.randn(a.shape, device=a.device, dtype=a.dtype, generator=rng)
            p = m.rows(block.back(e, on))
            h += gram(p, p)
        if bend:
            z = block.features(u)
            gram_features += gram(z, z)
            cross += gram(z, y)
            v = m.rows(u) - mean
            cov += gram(v, v)
            sy += gram(v, y - center)
        energy += y.square().sum(dtype=torch.double)
    variation = (m.rows(x) - center).square().sum(dtype=torch.double).clamp_min(1e-20)
    # Losses are per image. The offset is charged only once in the full dataset.
    scale = pixel_energy * n / variation
    ow = bw = t.new_zeros(())
    inverse = line = None
    if offset:
        if not h.trace() > 0:
            raise ValueError("Degenerate sheet metric")
        inverse = torch.cholesky_inverse(root(h / (n * m.locations), 1e-6)).float()
        ow = (scale * residual / (x.numel() * total)).float()
    if bend:
        # No movement can be propagated through a constant set of positions.
        if not cov.trace() > 0:
            return SheetPrior(block, mean, inverse, ow, t, None, bw)
        line = torch.cholesky_solve(sy, root(cov, 1e-6)).float()
        w = torch.cholesky_solve(cross, root(gram_features, 1e-6))
        rss = (energy + ((gram_features @ w - 2 * cross) * w).sum()).clamp_min(0)
        bw = (scale * rss / variation).float()
    return SheetPrior(block, mean, inverse, ow, t, line, bw)


@torch.no_grad()
def sheet_priors(net, data, mode, rng):
    if mode not in MODES:
        raise ValueError(f"Unknown sheet priors {mode}")
    if mode == "none":
        return []
    ids = torch.randperm(len(data), device=data.device, generator=rng)[:8192]
    x = data[ids] - getattr(net, "mean", 0)
    pixel_energy = x.var(0, correction=0).sum()
    terms = []
    for i, block in enumerate(net.blocks):
        offset = mode in ("offset", "both")
        bend = mode in ("bend", "both") and i + 1 < len(net.blocks)
        if not (offset or bend):
            break
        a = block.split(x)
        t = block.encode(a)
        if block.folds:
            count = max(128, 32768 // block.maps.locations)
            terms.append(
                calibrate(
                    block,
                    a[:count],
                    t[:count],
                    len(data),
                    pixel_energy,
                    offset,
                    bend,
                    rng,
                )
            )
        x = t.flatten(1)
    return terms
