import torch

from .mixture import Mixture, f64


class AutoregressiveMixture:
    """For latent feature maps: p(t) = product over locations, row by row, of p(t at the location | t at the locations above and to the left). One mixture over both together
    gives this conditional, the same at every location."""

    def __init__(self, T, k, reach=1, points=300000, steps=40, seed=0):
        """T: latent feature maps (n, M, G, G). A location sees the `reach` locations to its left and, in the `reach` rows above it, all up to `reach` columns away. Fitted to
        locations that have all these neighbours; at the borders the missing ones are integrated out."""
        n, M, G, _ = T.shape
        self.M, self.G, dev = M, G, T.device
        near = [
            (a, b)
            for a in range(-reach, 1)
            for b in range(-reach, reach + 1)
            if (a, b) <= (0, 0)
        ]
        kinds = {}
        for a in range(G):
            for b in range(G):
                kinds.setdefault(
                    tuple(
                        i
                        for i, (u, v) in enumerate(near)
                        if 0 <= a + u < G and 0 <= b + v < G
                    ),
                    [],
                ).append((a, b))
        # locations with the same existing neighbours together: where in the flattened map the channels of the neighbours, then of the location itself, are
        index = {
            s: torch.tensor(
                [
                    [
                        (m * G + a + near[i][0]) * G + b + near[i][1]
                        for i in s
                        for m in range(M)
                    ]
                    for a, b in at
                ],
                device=dev,
            )
            for s, at in kinds.items()
        }
        full = index[tuple(range(len(near)))]
        g = torch.Generator(device=dev).manual_seed(seed)
        pick = torch.randperm(n * len(full), generator=g, device=dev)[:points]
        joint = Mixture(
            T.flatten(1)[(pick // len(full))[:, None], full[pick % len(full)]],
            k,
            steps,
            seed,
        )
        self.groups = [
            (joint.only([i * M + m for i in s for m in range(M)]), at)
            for s, at in index.items()
        ]
        self.order = sorted(
            (int(row[-1]) % G**2, i, j)
            for i, (_, at) in enumerate(self.groups)
            for j, row in enumerate(at)
        )

    def local(self, T):
        """for every kind of location: its mixture, the index, and one row per image and location with the neighbours' channels first"""
        for f, at in self.groups:
            yield f, at, T.flatten(1)[:, at].flatten(0, 1).to(f64)

    def spread(self, out, at, r):
        """adds rows of `local` back to where they came from"""
        return out.index_add_(1, at.flatten(), r.reshape(len(out), -1).to(out.dtype))

    def loglik(self, T):
        return sum(
            (f.loglik(r) - f.loglik(r[:, : -self.M])).reshape(len(T), -1).sum(1)
            for f, _, r in self.local(T)
        )

    def sample(self, n, g):
        """location by location, row by row"""
        T = torch.zeros(n, self.M * self.G**2, device=g.device)
        for _, i, j in self.order:
            f, at = self.groups[i]
            T[:, at[j, -self.M :]] = f.sample(n, g, T[:, at[j, : -self.M]])
        return T.reshape(n, self.M, self.G, self.G)

    def score(self, T):
        out = torch.zeros_like(T).flatten(1)
        for f, at, r in self.local(T):
            s = f.score(r)
            s[:, : -self.M] -= f.score(r[:, : -self.M])
            self.spread(out, at, s)
        return out.reshape(T.shape)

    def curvature(self, T):
        """with the share every Gaussian has at a location held fixed: a location is pulled to where its neighbours predict it, and the neighbours to where it is predicted well"""
        parts = [
            (at, f.curved(f.parts(r).softmax(1), self.M)) for f, at, r in self.local(T)
        ]

        def apply(p):
            out = torch.zeros_like(p).flatten(1)
            for at, A in parts:
                self.spread(
                    out, at, (p.flatten(1)[:, at].flatten(0, 1)[:, None] @ A)[:, 0]
                )
            return out.reshape(p.shape)

        return apply

    def preconditioner(self, share, s2):
        """with one Gaussian of the same covariance as the mixture"""
        A = share * torch.eye(
            self.M * self.G**2, dtype=f64, device=self.groups[0][1].device
        )
        for f, at in self.groups:
            K = f.overall().curved(None, self.M).to(f64)
            for i in at:
                A[i[:, None], i] += s2 * K
        P = torch.linalg.inv(A).float()
        return lambda r: (r.flatten(1) @ P).reshape(r.shape)
