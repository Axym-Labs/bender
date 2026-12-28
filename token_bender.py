"""Experimental token BENDER. Fit through the projection with ordinary autograd.

For row tokens t and an orthonormal frame Q, the sheet is
g(t) = b + t Q^T + h(t)(I - QQ^T).
The same Q and same attention weights are used at every location.
Only h mixes patches. It reads t, which is invariant under the bend.
Thus arbitrary context dependence preserves the exact shear inverse.
The flattened tensor of all retained patch coordinates is the joint latent.

Example for RGB images at 32 x 32, as flat rows x in [0,1]::

    model = TokenBENDER(32, 3, 8, (96, 48, 16)).to(x)
    model.initialize(x[:4096])
    z = model.encode(x)            # 16 sites times 16 retained coordinates
    y = model.decode(z)
"""

import itertools

import torch
from torch import nn


class Context(nn.Module):
    """Attention followed by a shared feed-forward bend.

    Each attention head mixes source patches under categorical probabilities
    proportional to exp(query_i key_j^T / sqrt(width) + position_ij).
    The value average is the conditional mean of the selected source.
    """

    def __init__(self, sites, d, ambient, hidden, heads, width):
        super().__init__()
        self.heads, self.width = heads, width
        self.position = nn.Parameter(torch.zeros(heads, sites, sites))
        self.qkv = nn.Linear(d, 3 * heads * width, bias=False)
        # With zero input every hinge is centered, including the context branch.
        self.ridges = nn.Linear(d + heads * width, hidden, bias=False)
        self.out = nn.Linear(hidden, ambient, bias=False)
        nn.init.normal_(self.out.weight, std=0.01 / hidden**0.5)

    def _project(self, t):
        b, n, _ = t.shape
        q, k, v = (
            self.qkv(t).view(b, n, 3, self.heads, self.width).permute(2, 0, 3, 1, 4)
        )
        return q * self.width**-0.5, k, v

    @staticmethod
    def _join(t, values):
        return torch.cat((t, values.transpose(1, 2).flatten(2)), -1)

    def forward(self, t):
        q, k, v = self._project(t)
        p = (q @ k.mT + self.position).softmax(-1)
        h = self.ridges(self._join(t, p @ v)).relu()
        return self.out(h), (q, k, v, p, h > 0)

    @staticmethod
    def _softmax_diff(p, u):
        # The row softmax has a symmetric Jacobian.
        return p * (u - (p * u).sum(-1, keepdim=True))

    def push(self, direction, state):
        """Apply the differential to a perturbation of all input tokens."""
        q, k, v, p, active = state
        dq, dk, dv = self._project(direction)
        dp = self._softmax_diff(p, dq @ k.mT + q @ dk.mT)
        dh = self.ridges(self._join(direction, dp @ v + p @ dv))
        return self.out(dh * active)

    def pull(self, residual, state):
        """Apply the transposed differential, including key and query paths."""
        q, k, v, p, active = state
        adj = ((residual @ self.out.weight) * active) @ self.ridges.weight
        d = self.qkv.in_features
        local = adj[..., :d]
        values = adj[..., d:].reshape_as(v.transpose(1, 2)).transpose(1, 2)
        logits = self._softmax_diff(p, values @ v.mT)
        dq = (logits @ k) * self.width**-0.5
        dk = logits.mT @ q
        dv = p.mT @ values
        stacked = torch.stack((dq, dk, dv), 1).permute(0, 3, 1, 2, 4)
        return local + stacked.flatten(2) @ self.qkv.weight


class TokenSheet(nn.Module):
    """One block, including exact shears and one off-sheet correction."""

    def __init__(self, sites, ambient, d, hidden=256, heads=4, width=16):
        super().__init__()
        if not 0 < d < ambient:
            raise ValueError("Keep at least one reading and one displacement direction")
        self.axes = nn.Parameter(torch.eye(ambient, d))
        self.center = nn.Parameter(torch.zeros(ambient))
        self.register_buffer("scale", torch.ones(d))
        self.context = Context(sites, d, ambient, hidden, heads, width)

    def frame(self):
        q, r = torch.linalg.qr(self.axes)
        return q * r.diagonal().sign()

    @staticmethod
    def perpendicular(x, q):
        return x - (x @ q) @ q.T

    def shear(self, x, *, inverse=False):
        """Volume-preserving ambient map. Works on arbitrary off-sheet x."""
        q = self.frame()
        t = (x - self.center) @ q
        h, _ = self.context(t / self.scale)
        delta = self.perpendicular(h, q)
        return x - delta if inverse else x + delta

    def decode(self, t, q=None):
        q = self.frame() if q is None else q
        h, _ = self.context(t / self.scale)
        return self.center + t @ q.T + self.perpendicular(h, q)

    def encode(self, x, q=None):
        """Read the unchanged coordinates and take one Gauss–Newton CG step.

        J^T J = I + Dh^T P Dh for P = I - QQ^T. The line search
        minimizes the linearized error jointly over the whole token array.
        """
        q = self.frame() if q is None else q
        centered = x - self.center
        t = centered @ q
        h, state = self.context(t / self.scale)
        residual = self.perpendicular(centered - h, q)
        u = self.context.pull(residual, state) / self.scale
        v = self.perpendicular(self.context.push(u / self.scale, state), q)
        uu = u.square().sum((1, 2), keepdim=True)
        vv = v.square().sum((1, 2), keepdim=True)
        return t + u * (uu / (uu + vv).clamp_min(1e-20))


class TokenBENDER(nn.Module):
    """Stacks token sheets with shared local frames, one latent per image."""

    def __init__(
        self, size, channels, patch, dimensions, hidden=256, heads=4, width=16
    ):
        super().__init__()
        if (
            min(size, channels, patch, hidden, heads, width) <= 0
            or size % patch
            or not dimensions
        ):
            raise ValueError(
                "Check positive dimensions and non-overlapping patch tiling"
            )
        self.grid = size // patch
        self.patch, self.channels = patch, channels
        dims = [channels * patch**2, *dimensions]
        self.latent = self.grid**2 * dims[-1]
        self.blocks = nn.ModuleList(
            TokenSheet(self.grid**2, a, d, hidden, heads, width)
            for a, d in itertools.pairwise(dims)
        )

    def patches(self, x):
        n, p, c = self.grid, self.patch, self.channels
        x = x.reshape(len(x), c, n, p, n, p)
        return x.permute(0, 2, 4, 1, 3, 5).reshape(len(x), n * n, c * p * p)

    def pixels(self, x):
        n, p, c = self.grid, self.patch, self.channels
        x = x.reshape(len(x), n, n, c, p, p)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(len(x), -1)

    @torch.no_grad()
    def initialize(self, x):
        """Local PCA initialization on training images. Axes remain trainable."""
        u = self.patches(x)
        for block in self.blocks:
            rows = u.flatten(0, 1).double()
            block.center.copy_(rows.mean(0))
            eig, vec = torch.linalg.eigh(torch.cov(rows.T))
            d = block.axes.shape[1]
            block.axes.copy_(vec[:, -d:].flip(1))
            block.scale.copy_(eig[-d:].flip(0).clamp_min(0.01).sqrt())
            u = (u - block.center) @ block.axes

    def encode(self, x):
        t = self.patches(x)
        for b in self.blocks:
            t = b.encode(t)
        return t.flatten(1)

    def decode(self, z):
        t = z.reshape(len(z), self.grid**2, -1)
        for b in reversed(self.blocks):
            t = b.decode(t)
        return self.pixels(t)

    def forward(self, x, count=None):
        """Return all codes and reconstruct the first count images."""
        frames = [b.frame() for b in self.blocks]
        t = self.patches(x)
        for b, q in zip(self.blocks, frames, strict=True):
            t = b.encode(t, q)
        y = t[:count]
        for b, q in zip(reversed(self.blocks), reversed(frames), strict=True):
            y = b.decode(y, q)
        return t.flatten(1), self.pixels(y)
