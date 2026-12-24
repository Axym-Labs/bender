import math

import torch


class StandardNormal:
    """every latent coordinate independent, mean 0, spread 1: what a block's latent codes have by construction, apart from the independence"""
    def __init__(self, T):
        self.shape = T.shape[1:]

    def loglik(self, T):
        return -0.5 * T.flatten(1).double().square().sum(1) - self.shape.numel() / 2 * math.log(2 * math.pi)

    def sample(self, n, g):
        return torch.randn(n, *self.shape, generator=g, device=g.device)

    def score(self, T):
        return -T

    def curvature(self, T):
        return lambda p: p

    def preconditioner(self, H, s2):
        """approximate inverse of H + s2 x curvature, H being the average system of one location"""
        P = torch.linalg.inv(H + s2 * torch.eye(len(H), dtype=H.dtype, device=H.device)).float(); return lambda r: torch.einsum("nq...,qr->nr...", r, P)
