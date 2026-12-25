"""Controls with known truth: flat d-dimensional sheets in R^100 with known folds, and the metric for any
sequence of folds. The data comes from the generative process of the spec, run through the decoder of
blocks/block.py (`block`, `Generator`): what the network is fitted to invert is the same code run forwards."""
import numpy as np
import torch

import blocks

D = 100
unit = lambda v: v / np.linalg.norm(v)
f64 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=blocks.dev)


def block(A, folds):
    """Parallel folds (n, c, u) of a sheet as a block of blocks/block.py. A: orthonormal basis of the directions the block carries in (D x d); all normals n lie in them, all
    shifts u are perpendicular to them. decode is the generator, x = t A' + sum_j relu(n_j . x - c_j) u_j; coordinates and unfold are its exact inverse."""
    B = blocks.Block(blocks.Dense(A.shape[0]), A.shape[1]); B.b, B.L, B.c = f64(np.zeros(A.shape[0])), f64(A.T)[None], f64([c for _, c, _ in folds])
    B.N, B.V = f64(np.array([A.T @ n for n, _, _ in folds]).reshape(len(folds), A.shape[1]).T)[None], f64(np.array([u for _, _, u in folds]).reshape(len(folds), A.shape[0]))[None]; B.read = B.normal = f64(A); return B


class Generator:
    """The generative process of the spec. Points z on a flat sheet, in its coordinates; then, block by block from the sheet outwards: noise coordinates are added (a small spread
    in the new directions of the block) and the block folds, g(t) = t L + relu(t N - c) V. Each block carries in everything the block before put out. The network's target is
    `inverse`: from the image inwards, every block reads its sheet coordinates off again, which undoes its folds and drops its noise coordinates."""
    def __init__(self, blocks_):
        self.blocks = list(blocks_)                                              # from the sheet outwards

    def sample(self, z, noise=0.0, rng=None, inside=False):
        """noise: sd of the noise coordinates, one number or one per block. inside: also return what every block carries in (the sheet before its folds)"""
        t, seen = f64(z), []; sds = noise if np.ndim(noise) else [noise] * len(self.blocks)
        for B, sd in zip(self.blocks, sds):
            seen.append(t); t = B.decode(t)[0]
            if sd:
                e = f64(rng.normal(size=tuple(t.shape))) * sd; t = t + e - e @ B.normal @ B.normal.T
        out = t.cpu().numpy(); return (out, [q.cpu().numpy() for q in seen]) if inside else out

    def inverse(self, x, blocks_=None):
        """sheet coordinates after undoing the outermost `blocks_` blocks (default: all)"""
        t = f64(x)
        for B in self.blocks[::-1][:blocks_]:
            t = B.coordinates(t)
        return t.cpu().numpy()


def problem(kind, d, k, seed=11, spectrum=None, off_share=None, parallel=True):
    """A sheet with density `kind` ('uniform', 'clusters', anything else: heavy-tailed), folded k times.
    spectrum: sds of the sheet coordinates; off_share: shifts rescaled so that the folds put about this
    share of the total variance off the sheet. Samples come from the decoder of the block (`block`, `Generator`). parallel: all normals in the sheet and all shifts off it
    (n_j . u_i = 0 for every pair), the generative assumption of one block; otherwise normals lean off the
    sheet and every shift is only perpendicular to its own normal.
    Returns the folds (n, c, u), a sampler, the share of variance off the sheet, and a basis of the sheet."""
    rng = np.random.default_rng(seed)
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))
    m9 = min(9, d)
    cen = np.zeros((10, d)); cen[:, :m9] = 2.0 * rng.normal(size=(10, m9))
    sc = np.ones(d) if spectrum is None else spectrum

    def flat(m):
        """points on the flat sheet, in its coordinates"""
        if kind == "uniform":
            z = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(m, d))
        elif kind == "clusters":
            z = cen[rng.integers(10, size=m)] + rng.normal(size=(m, d))
        else:
            z = rng.exponential(size=(m, d)) - 1.0
        return z * sc

    base = lambda m: flat(m) @ A.T

    def build(scale):
        r2 = np.random.default_rng(seed + 1); pool = base(4000); folds = []
        for _ in range(k):
            n = unit(A @ unit(r2.normal(size=d)) + (0.0 if parallel else 0.5) * unit(r2.normal(size=D)))
            u = r2.normal(size=D); u = unit(u - A @ (A.T @ u) if parallel else u - (u @ n) * n) * r2.uniform(0.3, 0.8) * scale
            c = n @ pool[r2.integers(len(pool))]
            pool = pool + np.maximum(pool @ n - c, 0)[:, None] * u
            folds.append((n, c, u))
        off = pool - pool @ A @ A.T
        return folds, off.var(0).sum() / pool.var(0).sum()
    scale = 1.0
    if off_share is not None:
        for _ in range(12):
            scale *= np.sqrt(off_share / build(scale)[1])
    folds, sh = build(scale)

    gen = Generator([block(A, folds)]) if parallel else None

    def sample(m):
        if parallel:                                                             # one block: the decoder of blocks/block.py with these folds
            return gen.sample(flat(m))
        X = base(m)                                                              # folds that are not parallel are applied one after the other
        for n, c, u in folds:
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X
    return folds, sample, sh, A


def refold(Y, ops):
    """Inverse of the undo operations (n, c, u), applied in reverse order."""
    Y = Y.copy()
    for n, c, u in reversed(ops):
        Y += np.maximum(Y @ n - c, 0)[:, None] * u
    return Y


def reconstruction_error(Xtr_unf, Xte_unf, Xte_orig, ops, d):
    """Keep the top d principal directions of the unfolded data, fold back, and compare with the original
    test data. Returns the unexplained share of the test variance. With no ops this is PCA with d components."""
    mu = Xtr_unf.mean(0)
    lam, V = np.linalg.eigh(np.cov((Xtr_unf - mu).T))
    B = V[:, -d:]
    return float(np.sum((refold((Xte_unf - mu) @ B @ B.T + mu, ops) - Xte_orig) ** 2) / np.sum((Xte_orig - Xte_orig.mean(0)) ** 2))
