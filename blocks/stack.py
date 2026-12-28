"""One local fit per sheet, working inwards. No gradients or class labels."""

import torch

from training.paired import paired_axes

from .block import Block, gram, root
from .maps import Dense


class Intermediate(Block):
    """For outer sheets, add a quadratic cost for propagating small perturbations."""

    def __init__(self, maps, latent, seed=0):
        super().__init__(maps, latent, seed)
        self.rng = torch.Generator(device=self.g.device).manual_seed(19247 + seed)

    def coefficients(self, G, R, W, F, T, energy, ridge):
        if not self.folds:
            return W
        m = self.maps
        # Independently permuted centered maps preserve spatial covariance.
        u = T - T.mean(0)
        ids = torch.randperm(len(u), generator=self.rng, device=T.device)
        K = 0
        for t, d in self.chunks(T, u[ids]):
            change = m.apply(d, self.N) * self.activations(t)[1]
            z = m.around(torch.cat([d, change], 1))
            h = torch.cat([z.new_zeros(len(z), 1), z], 1)
            K += gram(h, h)
        ratio = (energy + ((G @ W - 2 * R) * W).sum()).clamp_min(0) / (
            energy - R[0].square().sum() / G[0, 0]
        ).clamp_min(1e-20)
        K *= ratio
        own = 1 + m.window // 2 * (self.M + self.folds)
        ref = K[:, own : own + self.M] @ F[1:]
        return torch.cholesky_solve(R + ref, root(G + K, ridge))


class Endpoint(Block):
    """Whole-bank dense regression. Cache the input second moment across rounds."""

    def fit(self, X, T, ridge=1e-6):
        q = self.M + 1
        G = R = diag = 0
        for a, t in self.chunks(X, T):
            z = self.features(t)
            G, R = G + gram(z, z), R + gram(z, a)
            diag = diag + a.square().sum(0, dtype=torch.double)
        F = torch.linalg.solve(G[:q, :q], R[:q])
        W = torch.cholesky_solve(R, root(G, ridge))
        if self.paired_normal is None:
            if not hasattr(self, "xx"):
                self.xx = sum(a.double().T @ a.double() for a in X.split(4096))
                self.source = (X.data_ptr(), X.shape)
            assert self.source == (X.data_ptr(), X.shape)
            z = torch.cat([torch.ones_like(T[:, :1]), T], 1).double()
            r = sum(
                t.T @ a.double()
                for a, t in zip(X.split(4096), z.split(4096), strict=True)
            )
            S = self.xx - r.T @ F - F.T @ (r - (z.T @ z) @ F)
            basis = torch.cholesky_solve(F[1:].T, root(S, 1e-5))
        else:
            basis = self.paired_normal.double()
        Q = torch.linalg.qr(basis).Q
        self.normal, self.read = Q.float(), (Q @ torch.linalg.inv(F[1:] @ Q)).float()
        self.middle, self.line = F[0].float(), F[1:].float()
        self.rest = ((diag - (R[:q] * F).sum(0)) / len(X)).clamp_min(0).float()
        W -= W @ Q @ Q.T
        W[:q] += F @ Q @ Q.T
        self.b, self.L, self.V = W[0].float(), W[None, 1:q].float(), W[None, q:].float()
        a = T[:25000]
        self.left = float((X[: len(a)] - self.decode(a)[0]).square().mean())
        return self.measure(T)


@torch.no_grad()
def construct(
    x,
    layout,
    *,
    pairs=None,
    strength=1.0,
    spatial_rounds=30,
    dense_rounds=160,
    points=640000,
    report=None,
):
    """Fit spatial blocks followed by one dense block. Pairs are optional flat views."""
    layers = []
    for i, (m, d, k) in enumerate(layout):
        dense = isinstance(m, Dense)
        if dense != (i == len(layout) - 1) or not 0 < d < m.patch_dim:
            raise ValueError(
                "Expected spatial blocks then a dense block with strictly decreasing dimension"
            )
        block = (Endpoint if dense else Intermediate)(m, d)
        X = block.split(x)
        n = block.total = len(X)
        size = n if dense else min(n, points // m.locations)
        turned = n // 2 if dense else min(n // 2, points // 5 // m.locations)
        rounds = dense_rounds if dense else spatial_rounds

        def sample(X=X, n=n, size=size, block=block):
            return (
                X
                if size == n
                else X[torch.randperm(n, generator=block.g, device=X.device)[:size]]
            )

        u = sample()
        rand = torch.randn(m.patch_dim, d, generator=block.g, device=X.device)
        if pairs is not None:
            a, b = pairs
            start, _, _ = paired_axes(m.split(a), m.split(b), d, strength)
            block.paired_normal = start
        elif dense:
            start = (
                torch.linalg.eigh(torch.cov(u.double().T)).eigenvectors[:, -d:].float()
            )
        else:
            start = torch.linalg.qr(rand).Q
        block.fit(u, m.mix(u, start))
        block.fit(u, block.encode(u))
        t = block.encode(u)
        block.add_folds(t, k)
        block.fit(u, t)
        for j in range(1, rounds + 1):
            u = sample() if j < rounds else X
            t = block.encode(u)
            ids = torch.randint(len(u), (turned,), generator=block.g, device=X.device)
            block.turn(u[ids], t[ids])
            block.fit(u, t)
        layers.append(block)
        if report:
            report(i, block)
        if not dense:

            def encode(v, block=block):
                return torch.cat(
                    [block.encode(block.split(r)).flatten(1) for r in v.split(256)]
                )

            x = encode(x)
            if pairs is not None:
                pairs = tuple(encode(v) for v in pairs)
    return layers
