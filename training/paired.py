"""Two views share content. Only fitting sees the pairing."""

import torch
from torch.nn import functional as F


def nce(v, temp=0.2):
    """First and second halves are corresponding views. Predict the partner."""
    n = len(v)
    if n < 4 or n % 2 or temp <= 0:
        raise ValueError("Expected at least two pairs and positive temperature")
    v = F.normalize(v)
    sim = (v @ v.T) / temp
    j = torch.arange(n, device=v.device)
    return F.cross_entropy(sim.fill_diagonal_(-torch.inf), (j + n // 2) % n)


def contrast(z, temp=0.15, *, whiten=False):
    """Use standardized coordinates, optionally removing cross-correlations first."""
    z = z.flatten(1)
    if whiten:
        # Match the forward covariance constraint inside the partner likelihood.
        # The decoder always sees the unmodified coordinates.
        u = z - z.mean(0)
        if len(u) <= u.size(1):
            raise ValueError("Whitening needs more views than latent coordinates")
        cov = u.T @ u / len(u)
        ridge = (1e-5 * cov.diag().mean()).clamp_min(1e-12)
        root = torch.linalg.cholesky(
            cov + ridge * torch.eye(len(cov), device=z.device, dtype=z.dtype)
        )
        z = torch.linalg.solve_triangular(root, u.T, upper=False).T
    return nce(F.batch_norm(z, None, None, training=True), temp)


@torch.no_grad()
def paired_axes(a, b, d, strength):
    """Generalized PCA for corresponding image batches in (batch, channel, ...) form.

    A and B have independent locations conditional on the paired images.
    The local scatter is pooled over positions, the paired cross moment uses
    image means. A dense layer has one location. Returns a Euclidean basis for
    the normal subspace, normalized retained variance and mean view agreement.
    """
    if (
        a.shape != b.shape
        or a.ndim < 2
        or len(a) < 2
        or not 0 < d <= a.size(1)
        or strength < 0
    ):
        raise ValueError("Check pair shape, rank and strength")

    def moments(x):
        x = x.reshape(len(x), x.size(1), -1)
        m = x.mean(2).double()
        # Subtract channel means before accumulating patch scatter.
        r = x.transpose(1, 2).reshape(-1, x.size(1)).double() - m.mean(0)
        return m - m.mean(0), r.T @ r / len(r)

    u, c = moments(a)
    v, h = moments(b)
    c = (c + h) * 0.5
    k = (u.T @ v + v.T @ u) / (2 * len(a))
    val, vec = torch.linalg.eigh(c)
    valid = val > val[-1] * 1e-8
    if valid.sum() < d:
        raise ValueError("Insufficient independent directions in paired inputs")
    root = vec[:, valid] * val[valid].rsqrt()
    obj = c @ c / c.trace() + (strength / d) * k
    w = root @ torch.linalg.eigh(root.T @ obj @ root).eigenvectors[:, -d:]
    basis = torch.linalg.qr(w).Q
    return basis.to(a), (c @ w).square().sum() / c.trace(), (w * (k @ w)).sum() / d


class PairedLoss:
    """Gradient fit with a partner likelihood on the full latent.

    views(batch) must return two tensors of the same shape as batch. The first
    is also the reconstruction target. Energy puts the loss in image SSE units.
    """

    def __init__(self, x, views, strength, temp=0.15, *, whiten=False):
        if strength < 0 or temp <= 0:
            raise ValueError("Check pair strength and temperature")
        self.energy = x.var(0).sum().detach()
        self.views = views
        self.strength = strength
        self.temp = temp
        self.whiten = whiten

    def project(self, net, x, n, progress):
        z = net.encode(x)
        return z, net.decode(z[:n])

    def reconstruction(self, a, y, progress):
        return (y - a).square().sum() / len(a)

    def __call__(self, net, x, progress):
        a, b = self.views(x)
        if a.shape != x.shape or b.shape != x.shape:
            raise ValueError("Both views must match the input batch")
        z, y = self.project(
            net, torch.cat([a, b]) if self.strength else a, len(x), progress
        )
        loss = self.reconstruction(a, y, progress)
        if self.strength:
            loss = loss + self.energy * self.strength * contrast(
                z, self.temp, whiten=self.whiten
            )
        return loss
