"""Controls with known truth: flat d-dimensional sheets in R^100 with known folds, and the metric for any
sequence of folds."""
import numpy as np

D = 100
unit = lambda v: v / np.linalg.norm(v)


def problem(kind, d, k, seed=11, spectrum=None, off_share=None, parallel=True):
    """A sheet with density `kind` ('uniform', 'clusters', anything else: heavy-tailed), folded k times.
    spectrum: sds of the sheet coordinates; off_share: shifts rescaled so that the folds put about this
    share of the total variance off the sheet. parallel: all normals in the sheet and all shifts off it
    (n_j . u_i = 0 for every pair), the generative assumption of one block; otherwise normals lean off the
    sheet and every shift is only perpendicular to its own normal.
    Returns the folds (n, c, u), a sampler, the share of variance off the sheet, and a basis of the sheet."""
    rng = np.random.default_rng(seed)
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))
    m9 = min(9, d)
    cen = np.zeros((10, d)); cen[:, :m9] = 2.0 * rng.normal(size=(10, m9))
    sc = np.ones(d) if spectrum is None else spectrum

    def base(m):
        if kind == "uniform":
            z = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(m, d))
        elif kind == "clusters":
            z = cen[rng.integers(10, size=m)] + rng.normal(size=(m, d))
        else:
            z = rng.exponential(size=(m, d)) - 1.0
        return (z * sc) @ A.T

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

    def sample(m):
        X = base(m)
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
