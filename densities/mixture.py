import math

import torch

f64 = torch.float64


class Mixture:
    def __init__(self, T, k, steps=40, seed=0):
        """k Gaussians with full covariances, fitted to the sheet coordinates T (a feature map is taken as one vector) by EM, started with k-means. Small ones lean on the overall
        covariance. k = 1: a Gaussian with the covariance of T."""
        self.shape = T.shape[1:]
        T = T.flatten(1).to(f64)
        n, d = T.shape
        dev = T.device
        g = torch.Generator(device=dev).manual_seed(seed)
        m = T[torch.randperm(n, generator=g, device=dev)[:k]].clone()
        S = torch.cov(T.T)
        one = torch.eye(d, dtype=f64, device=dev)
        for _ in range(8 if k > 1 else 0):
            a = torch.cdist(T.float(), m.float()).argmin(1)
            c = torch.bincount(a, minlength=k)
            m = torch.where(
                c[:, None] > 0,
                torch.zeros_like(m).index_add_(0, a, T) / c.clamp(min=1)[:, None],
                m,
            )
        r = torch.nn.functional.one_hot(
            torch.cdist(T.float(), m.float()).argmin(1), k
        ).to(f64)
        for _ in range(steps if k > 1 else 1):
            c = r.sum(0) + 1e-9
            m = (r.T @ T) / c[:, None]
            a = (d / (c + d))[:, None, None]
            C = (
                torch.stack([(T * r[:, j : j + 1]).T @ T / c[j] for j in range(k)])
                - m[:, :, None] * m[:, None, :]
            )
            self.set(c / n, m, (1 - a) * C + a * S + 1e-6 * torch.trace(S) / d * one)
            r = self.parts(T).softmax(1)

    def set(self, w, m, S):
        self.w, self.m, self.S = w, m, S
        self.L = torch.linalg.cholesky(S)
        self.Li = torch.linalg.solve_triangular(
            self.L,
            torch.eye(S.shape[1], dtype=f64, device=S.device).expand_as(S),
            upper=False,
        )
        return self

    def only(self, i):
        """the mixture of the coordinates i alone"""
        q = Mixture.__new__(Mixture).set(self.w, self.m[:, i], self.S[:, i][:, :, i])
        q.shape = torch.Size([len(i)])
        return q

    def parts(self, T):
        """log of weight x density of every Gaussian (columns) for every row of T; T may hold only the first coordinates"""
        T = T.flatten(1).to(f64)
        q = T.shape[1]
        Li = self.Li[:, :q, :q]
        one = (
            self.w.log()
            + Li.diagonal(dim1=1, dim2=2).log().sum(1)
            - q / 2 * math.log(2 * math.pi)
        )
        return torch.stack(
            [
                one[j] - 0.5 * ((T - self.m[j, :q]) @ Li[j].T).square().sum(1)
                for j in range(len(one))
            ],
            1,
        )

    def loglik(self, T):
        return self.parts(T).logsumexp(1)

    def sample(self, n, g, given=None):
        """n rows of sheet coordinates; or, for every row of `given` (the first coordinates), the remaining ones"""
        p = self.w.expand(n, -1) if given is None else self.parts(given).softmax(1)
        j = torch.multinomial(p, 1, generator=g)[:, 0]
        q = 0 if given is None else given.shape[1]
        e = torch.randn(n, self.m.shape[1], generator=g, device=g.device, dtype=f64)
        if q:
            e[:, :q] = (
                (given.to(f64) - self.m[j, :q])[:, None]
                @ self.Li[j][:, :q, :q].transpose(1, 2)
            )[:, 0]
        x = (self.m[j] + (self.L[j] @ e[:, :, None])[..., 0])[:, q:].float()
        return x if q else x.reshape(n, *self.shape)

    def score(self, T):
        """T may hold only the first coordinates"""
        t = T.flatten(1).to(f64)
        q = t.shape[1]
        r = self.parts(T).softmax(1)
        Li = self.Li[:, :q, :q]
        return (
            -sum(
                r[:, j : j + 1] * ((t - self.m[j, :q]) @ Li[j].T @ Li[j])
                for j in range(len(self.w))
            )
            .float()
            .reshape(T.shape)
        )

    def curved(self, r, last=0):
        """sum over Gaussians of share r x inverse covariance, a matrix for every row of r; last: only of the last coordinates given the others"""
        k, d = self.m.shape
        Li = self.Li[:, -last:]
        K = (Li.transpose(1, 2) @ Li).float()
        return K[0] if k == 1 else (r.float() @ K.reshape(k, -1)).reshape(-1, d, d)

    def curvature(self, T):
        """with the share every Gaussian has in a row held fixed, which keeps it positive"""
        A = self.curved(self.parts(T).softmax(1))
        return lambda p: (p.flatten(1)[:, None] @ A)[:, 0].reshape(p.shape)

    def overall(self):
        """one Gaussian with the mean and covariance of the mixture"""
        m = self.w @ self.m
        S = (
            torch.einsum("k,kab->ab", self.w, self.S)
            + (self.w[:, None] * self.m).T @ self.m
            - m[:, None] * m
        )
        return Mixture.__new__(Mixture).set(self.w.new_ones(1), m[None], S[None])

    def preconditioner(self, share, s2):
        """with the overall covariance"""
        K = self.overall().curved(None).to(f64)
        P = torch.linalg.inv(
            share * torch.eye(len(K), dtype=f64, device=K.device) + s2 * K
        ).float()
        return lambda r: (r.flatten(1) @ P).reshape(r.shape)
