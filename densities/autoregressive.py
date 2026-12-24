import torch

from .mixture import Mixture, f64


class AutoregressiveMixture:
    """For latent feature maps: p(t) = product over locations, row by row, of p(t at the location | t at the locations above and to the left). One mixture over both together
    gives this conditional, the same at every location."""
    def __init__(self, T, k, reach=1, points=300000, steps=40, seed=0):
        """T: latent feature maps (n, M, G, G). A location sees the `reach` locations to its left and, in the `reach` rows above it, all up to `reach` columns away. Fitted to
        locations that have all these neighbours; at the borders the missing ones are integrated out."""
        self.M, self.G = T.shape[1], T.shape[2]; self.near = [(a, b) for a in range(-reach, 1) for b in range(-reach, reach + 1) if (a, b) < (0, 0)]; self.borders = {}
        inside = [(a, b) for a in range(self.G) for b in range(self.G) if len(self.seen(a, b)) == len(self.near)]; g = torch.Generator(device=T.device).manual_seed(seed)
        rows = torch.cat([self.rows(T, a, b) for a, b in inside]); self.joint = Mixture(rows[torch.randperm(len(rows), generator=g, device=T.device)[:points]], k, steps, seed)

    def seen(self, a, b):
        """which neighbours of location (a, b) exist"""
        return [i for i, (u, v) in enumerate(self.near) if 0 <= a + u < self.G and 0 <= b + v < self.G]

    def rows(self, T, a, b):
        """the latent channels of the neighbours, then those of the location itself"""
        return torch.cat([T[:, :, a + self.near[i][0], b + self.near[i][1]] for i in self.seen(a, b)] + [T[:, :, a, b]], 1).to(f64)

    def at(self, a, b):
        s = tuple(self.seen(a, b)); M = self.M
        if s not in self.borders:
            self.borders[s] = self.joint.only([i * M + j for i in (*s, len(self.near)) for j in range(M)])
        return self.borders[s]

    def loglik(self, T):
        """the sum over locations"""
        out = 0
        for a in range(self.G):
            for b in range(self.G):
                f, r = self.at(a, b), self.rows(T, a, b); out = out + f.loglik(r) - (f.loglik(r[:, :-self.M]) if r.shape[1] > self.M else 0)
        return out

    def sample(self, n, g):
        """location by location, row by row"""
        T = torch.zeros(n, self.M, self.G, self.G, device=g.device)
        for a in range(self.G):
            for b in range(self.G):
                u = self.rows(T, a, b)[:, :-self.M]; T[:, :, a, b] = self.at(a, b).sample(n, g, u if u.shape[1] else None)
        return T
