#!/usr/bin/env python3
"""
Finding a fold's direction from slice statistics (no pieces, no creases).

A fold x -> x + relu(n.x - c) u leaves n.x unchanged, so within a slice
{n.x = s} it is a pure translation by relu(s - c) u. Its signature is a kink
at s = c in the slice mean E[x | n.x = s], with slope jump u.

Kink statistic J(n, c): how much of the (whitened) data the term relu(s - c)
explains beyond a constant, s and s^2 (which absorb smooth bending from the
other folds):  J = RSS[1, s, s^2] - RSS[1, s, s^2, relu(s - c)],  s = n.x.
Everything is done in whitened coordinates x~ (identity covariance), so every
direction is weighted by its own noise level; n~ is a unit vector there.

Two ways to find n are tried here:
  A. climb J(n~, c) by gradient ascent on the sphere from some start;
  B. take candidate directions from the data's third-moment tensor
     K = E[x~ (x) x~ (x) x~] (its top singular subspace), then climb J inside
     that subspace.
"""
import time

import numpy as np

import fold_peel_samples as F


def unit(v):
    return v / np.linalg.norm(v)


class Problem:
    def __init__(self, D, d, k, N, seed, n_test=None):
        rng = np.random.default_rng(seed)
        self.folds, sample = F.make_data(D, d, k, rng)
        X = sample(N)
        self.mu = X.mean(0)
        lam, V = np.linalg.eigh(np.cov((X - self.mu).T))
        keep = lam > 1e-10 * lam.max()                  # drop exactly flat directions
        self.V, self.lam = V[:, keep], lam[keep]
        self.Xw = self.whiten(X)
        self.Xt = self.whiten(sample(n_test or N))
        self.D, self.d, self.k, self.N = D, d, k, N
        self.r = self.Xw.shape[1]
        # true folds as (unit n~, c~) in whitened coordinates
        self.true = []
        for n, c, u in self.folds:
            nt = (self.V.T @ n) * np.sqrt(self.lam)
            sc = np.linalg.norm(nt)
            self.true.append((nt / sc, (c - n @ self.mu) / sc))
        self.Nt = np.array([t[0] for t in self.true])

    def whiten(self, X):
        return ((X - self.mu) @ self.V) / np.sqrt(self.lam)

    def best_match(self, n):
        cos = np.abs(self.Nt @ n)
        return int(np.argmax(cos)), float(cos.max())


def kink(Xw, n, c, grad=False, p=2, Y=None):
    """J(n, c), kink vector, and optionally the gradient wrt n and c.

    Smooth part: 1, s, ..., s^p. With p = 2 the statistic keeps only what a
    parabola cannot explain. That matters: the parabolic part of all folds
    together is a quadratic form in n, whose maximum is an eigenvector (a
    mixture of folds), while the remaining part falls off with the third and
    higher powers of the overlap with a fold normal and peaks at single folds."""
    if Y is None:
        Y = Xw                                           # coordinates whose slice means are examined
    s = Xw @ n
    act = s > c
    tau = s; dtau = 1.0
    cols = [np.ones_like(s), s] + [tau ** m for m in range(2, p + 1)]
    F0 = np.stack(cols, 1)
    F1 = np.c_[F0, np.where(act, s - c, 0.0)]

    def fit(Fm):
        FX = Fm.T @ Y
        W = np.linalg.solve(Fm.T @ Fm, FX)
        return W, np.sum(W * FX)
    W0, e0 = fit(F0)
    W1, e1 = fit(F1)
    J = e1 - e0
    if not grad:
        return J, W1[-1]
    derivs = [(1, np.ones_like(s))] + [(m, m * tau ** (m - 1) * dtau) for m in range(2, p + 1)]

    def dRSS_ds(Fm, W, dv):
        out = np.zeros_like(s); last = None
        for col, dF in dv:
            Rw = Y @ W[col] - Fm @ (W @ W[col])           # residual . w_col, per sample
            out += dF * Rw; last = Rw
        return -2 * out, last
    g0, _ = dRSS_ds(F0, W0, derivs)
    g1, Rw3 = dRSS_ds(F1, W1, derivs + [(p + 1, act.astype(float))])
    gn = Xw.T @ (g0 - g1)
    gc = -2 * np.sum(Rw3[act])
    return J, W1[-1], gn, gc


def climb(Xw, n0, c0, iters=150, basis=None, p=2, Y=None):
    """Gradient ascent on J over the unit sphere (optionally inside the span
    of `basis`) and over c, with backtracking."""
    n = unit(n0); c = c0; step = 0.1
    J, v, gn, gc = kink(Xw, n, c, grad=True, p=p, Y=Y)
    for _ in range(iters):
        if basis is not None:
            gn = basis @ (basis.T @ gn)
        gt = gn - (gn @ n) * n
        gnorm = np.sqrt(gt @ gt + gc * gc)
        if gnorm < 1e-12:
            break
        moved = False
        while step > 1e-6:
            n2 = unit(n + step * gt / gnorm)
            c2 = float(np.clip(c + step * gc / gnorm, -1.6, 1.6))
            J2, v2, gn2, gc2 = kink(Xw, n2, c2, grad=True, p=p, Y=Y)
            if J2 > J:
                n, c, J, v, gn, gc = n2, c2, J2, v2, gn2, gc2
                step *= 1.5; moved = True
                break
            step *= 0.5
        if not moved:
            break
    return n, c, J


def placebo(Xw, rng, m=200, basis=None, p=2, Y=None):
    out = []
    for _ in range(m):
        g = rng.normal(size=Xw.shape[1])
        if basis is not None:
            g = basis @ (basis.T @ g)
        out.append(kink(Xw, unit(g), 0.0, p=p, Y=Y)[0])
    return np.mean(out), np.std(out)


def third_moment_subspace(Xw, chunk=1000):
    """Mode-1 unfolding of K = E[x (x) x (x) x] and its singular vectors."""
    N, r = Xw.shape
    K = np.zeros((r, r * r))
    for i in range(0, N, chunk):
        Xb = Xw[i:i + chunk]
        K += Xb.T @ (Xb[:, :, None] * Xb[:, None, :]).reshape(len(Xb), r * r)
    K /= N
    U, sv, _ = np.linalg.svd(K, full_matrices=False)
    return U, sv


# ===================================================== statistical peeling
def whitener(X):
    mu = X.mean(0)
    lam, V = np.linalg.eigh(np.cov((X - mu).T))
    keep = lam > 1e-10 * lam.max()
    V, lam = V[:, keep], lam[keep]
    return mu, V, lam


def peel_statistical(X, Xtest, max_folds, q_clean=1, m_try=4, z_min=8.0, truth=None, verbose=True, seed=0,
                     others=(), ops_out=None):
    """Peel folds using slice statistics only.

    Each round: whiten; take start directions from the eigenvectors of the
    second-moment matrices E[z x x^T] of the low-variance channels z; for each,
    scan the kink offset and climb the kink statistic; keep the candidate with
    the best held-out score; undo it (subtract relu(s - c) times the fitted
    kink vector) on training and held-out data alike."""
    rng = np.random.default_rng(seed)
    X, Xtest = X.copy(), Xtest.copy()
    others = [o.copy() for o in others]              # carried along, never used for decisions
    found, log = [], []
    for it in range(max_folds):
        t0 = time.time()
        mu, V, lam = whitener(X)
        W = V / np.sqrt(lam)                           # x~ = (x - mu) W
        Xw, Xt = (X - mu) @ W, (Xtest - mu) @ W
        N, r = Xw.shape
        S = np.zeros((r, r))
        for a in range(q_clean):
            M = (Xw * Xw[:, a:a + 1]).T @ Xw / N
            M[:q_clean, :] = 0; M[:, :q_clean] = 0
            S += M @ M
        ev, Ev = np.linalg.eigh(S); Ev = Ev[:, ::-1]
        Bfull = np.eye(r)[:, q_clean:]
        m0, s0 = placebo(Xw, rng, m=60, basis=Bfull)
        best = None
        grid = np.linspace(-1.4, 1.4, 15)
        for e in range(m_try):
            n0 = Ev[:, e]
            c0 = grid[np.argmax([kink(Xw, n0, cc)[0] for cc in grid])]
            n, c, J = climb(Xw, n0, c0, iters=100, basis=Bfull)
            zt = (kink(Xt, n, c)[0] - m0) / s0
            if best is None or zt > best[0]:
                best = (zt, n, c)
        zt, n, c = best
        test_off = float(np.sqrt(np.cov((Xtest - mu).T @ np.eye(1)).trace())) if False else None
        if zt < z_min:
            if verbose:
                print(f"  round {it + 1}: best held-out z {zt:.1f} < {z_min}: stop", flush=True)
            break
        v = kink(Xw, n, c)[1]                           # kink vector, whitened coordinates
        n_amb = W @ n                                   # s = (x - mu) . n_amb
        u_amb = (V * np.sqrt(lam)) @ v
        for Z in [X, Xtest] + others:
            s = (Z - mu) @ n_amb
            Z -= np.maximum(s - c, 0)[:, None] * u_amb
        if ops_out is not None:
            ops_out.append((n_amb, c + mu @ n_amb, u_amb))
        entry = dict(z=float(zt), n=n_amb / np.linalg.norm(n_amb), c=c)
        msg = ""
        if truth is not None:
            cos = np.abs(truth @ entry["n"])
            entry["fold"], entry["cos"] = int(np.argmax(cos)) + 1, float(cos.max())
            msg = f", nearest true fold {entry['fold']} (cos {entry['cos']:.3f})"
        lam_t = np.linalg.eigvalsh(np.cov(Xtest.T))
        entry["offsheet_sd"] = float(np.sqrt(max(lam_t[0], 0)))
        found.append(entry)
        if verbose:
            print(f"  round {it + 1}: held-out z {zt:.0f}{msg}; smallest held-out standard deviation now "
                  f"{entry['offsheet_sd']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    return (found, X, Xtest, others) if others else (found, X, Xtest)


# ============================================ general peeling (sheet dimension d)
def start_directions(Xw, d, m, rng, sub=20000, chunk=4000):
    """Start directions for fold normals inside the d highest-variance
    (whitened) coordinates: eigenvectors of sum_a M_a^2, where
    M_a = E[x_a x_top x_top^T] and a runs over the low-variance channels."""
    N, r = Xw.shape
    q = r - d
    Xs = Xw[rng.choice(N, sub, replace=False)] if N > sub else Xw
    G = np.zeros((q, d * d))
    for i in range(0, len(Xs), chunk):
        top = Xs[i:i + chunk, q:]
        G += Xs[i:i + chunk, :q].T @ (top[:, :, None] * top[:, None, :]).reshape(len(top), d * d)
    Mq = (G / len(Xs)).reshape(q, d, d)
    S = np.einsum("aij,ajk->ik", Mq, Mq)
    ev, Ev = np.linalg.eigh(S)
    out = np.zeros((m, r))
    out[:, q:] = Ev[:, ::-1][:, :m].T
    return out


def peel_general(X, Xval, d, rounds, m_try=3, iters=60, others=(), truth=None, seed=0,
                 verbose=True, every=None, callback=None, polish=False):
    """Statistical peeling when the sheet has dimension d in the data's span.

    Each round re-whitens the current data. Normals are searched among the d
    highest-variance whitened coordinates; the kink statistic is computed on
    all coordinates; the candidate with the best held-out score is undone on
    every data set passed in (X, Xval and `others`, in place on copies).
    Returns the undo operations (n, c, u): x -> x - relu(n.x - c) u, n.u = 0."""
    rng = np.random.default_rng(seed)
    X, Xval = X.copy(), Xval.copy()
    others = [o.copy() for o in others]
    ops, log = [], []
    for it in range(rounds):
        t0 = time.time()
        mu, V, lam = whitener(X)
        W = V / np.sqrt(lam)
        Xw, Xv = (X - mu) @ W, (Xval - mu) @ W
        r = Xw.shape[1]; q = r - d
        if q < 1:
            break
        Bfull = np.eye(r)[:, q:]
        m0, s0 = placebo(Xw, rng, m=30, basis=Bfull)
        best = None
        grid = np.linspace(-1.4, 1.4, 15)
        for n0 in start_directions(Xw, d, m_try, rng):
            c0 = grid[np.argmax([kink(Xw, n0, cc)[0] for cc in grid])]
            n, c, J = climb(Xw, n0, c0, iters=iters, basis=Bfull)
            if polish:                                   # then let the normal leave the top-d coordinates
                n, c, J = climb(Xw, n, c, iters=iters, basis=None)
            zt = (kink(Xv, n, c)[0] - m0) / s0
            if best is None or zt > best[0]:
                best = (zt, n, c)
        zt, n, c = best
        v = kink(Xw, n, c)[1]
        n_amb = W @ n
        u_amb = (V * np.sqrt(lam)) @ v
        c_amb = c + mu @ n_amb
        for Z in [X, Xval] + others:
            Z -= np.maximum(Z @ n_amb - c_amb, 0)[:, None] * u_amb
        ops.append((n_amb, c_amb, u_amb))
        entry = dict(z=float(zt))
        if truth is not None:
            cos = np.abs(truth @ (n_amb / np.linalg.norm(n_amb)))
            entry["fold"], entry["cos"] = int(np.argmax(cos)) + 1, float(cos.max())
        if callback is not None and every and (it + 1) % every == 0:
            entry.update(callback(X, others, ops))
        log.append(entry)
        if verbose and (every is None or (it + 1) % every == 0 or it == 0):
            extra = "".join(f", {k_} {v_:.5f}" if isinstance(v_, float) else f", {k_} {v_}" for k_, v_ in entry.items() if k_ != "z")
            print(f"  round {it + 1}: held-out z {zt:.0f}{extra}  [{time.time() - t0:.0f}s]", flush=True)
    return ops, log, X, Xval, others


def refold(Y, ops):
    """Inverse of the undo operations, applied in reverse order."""
    Y = Y.copy()
    for n, c, u in reversed(ops):
        Y += np.maximum(Y @ n - c, 0)[:, None] * u
    return Y


def reconstruction_error(Xtr_unf, Xte_unf, Xte_orig, ops, d):
    """Keep the top d principal directions of the unfolded data, fold back,
    and compare with the original test data. Returns the unexplained share of
    the test variance. With no ops this is PCA with d components."""
    mu = Xtr_unf.mean(0)
    lam, V = np.linalg.eigh(np.cov((Xtr_unf - mu).T))
    B = V[:, -d:]
    Yhat = (Xte_unf - mu) @ B @ B.T + mu
    Xhat = refold(Yhat, ops)
    return float(np.sum((Xhat - Xte_orig) ** 2) / np.sum((Xte_orig - Xte_orig.mean(0)) ** 2))


# ============================================ peeling with a kink that every part of the slice must share
#
# A fold moves every point of a slice {n.x = s} by the same vector relu(s - c) u.
# The slice mean also bends when the mix of points in the slice changes with s,
# which is not a fold. The two differ in the parts of the slice: under a fold
# each part shows the same kink; under a change of mix no part does.
#
# Parts are cells of the position within the slice: the coordinates left after
# removing the components along the shift and along the normal. The fold does
# not change them, so a point keeps its part on both sides of the hyperplane.
# The smooth background 1, s, s^2 is fitted separately in every part; the hinge
# relu(s - c) is common to all parts. Only that common hinge counts as evidence
# and only it is undone.

def make_sheet(D, d, k, rng, kind="uniform", eta=0.5, smin=0.3, smax=0.8):
    """Flat d-dimensional sheet in R^D with a chosen density, folded k times in
    sequence (folds drawn as in fold_peel_samples.make_data).
    kind: 'uniform' patch, 'clusters' (10 Gaussian clusters whose centres differ
    in 9 sheet directions), 'sparse' (independent skewed heavy-tailed coordinates)."""
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))
    cen = np.zeros((10, d)); cen[:, :9] = 2.0 * rng.normal(size=(10, 9))

    def base(m):
        if kind == "uniform":
            Zc = rng.uniform(-2, 2, size=(m, d))
        elif kind == "clusters":
            Zc = cen[rng.integers(10, size=m)] + rng.normal(size=(m, d))
        elif kind == "sparse":
            Zc = rng.exponential(size=(m, d)) - 1.0
        else:
            raise ValueError(kind)
        return Zc @ A.T

    pool = base(4000)
    folds = []
    for _ in range(k):
        n = unit(A @ unit(rng.normal(size=d)) + eta * unit(rng.normal(size=D)))
        u = rng.normal(size=D)
        u = unit(u - (u @ n) * n) * rng.uniform(smin, smax)
        c = n @ pool[rng.integers(len(pool))]
        pool = pool + np.maximum(pool @ n - c, 0)[:, None] * u
        folds.append((n, c, u))

    def sample(m):
        X = base(m)
        for n, c, u in folds:
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X

    return folds, sample


def slice_position(Xc, n_amb, u_amb):
    """Position within the slice: what is left of each (centred) point after
    removing its components along the shift and along the normal."""
    uh = unit(u_amb)
    nh = unit(n_amb - (n_amb @ uh) * uh)
    return Xc - np.outer(Xc @ uh, uh) - np.outer(Xc @ nh, nh)


def nearest(Y, C):
    return np.argmin((C ** 2).sum(1)[None] - 2.0 * (Y @ C.T), 1)


def kmeans(Y, K, rng, iters=10, sub=20000):
    Ys = Y[rng.choice(len(Y), min(sub, len(Y)), replace=False)]
    C = Ys[rng.choice(len(Ys), K, replace=False)].copy()
    for _ in range(iters):
        a = nearest(Ys, C)
        for k in range(K):
            if np.any(a == k):
                C[k] = Ys[a == k].mean(0)
    return C


def kink_parts(Xw, s, c, g, K):
    """Hinge relu(s - c) on top of a smooth background 1, s, s^2 fitted separately
    in each of the K parts g. Returns the gain of one hinge common to all parts,
    the gain when every part has its own hinge, and the common kink vector.
    Same numbers as kink_parts_dense, computed part by part."""
    order = np.argsort(g, kind="stable")
    gs, ss, Xs = g[order], s[order], Xw[order]
    starts = np.searchsorted(gs, np.arange(K))
    present = np.unique(gs)
    st = starts[present]
    P = np.stack([np.ones_like(ss), ss, ss ** 2], 1)                       # background, N x 3
    r = np.maximum(ss - c, 0.0)
    M = np.add.reduceat((P[:, :, None] * P[:, None, :]).reshape(len(ss), 9), st, axis=0).reshape(-1, 3, 3)
    Minv = np.linalg.pinv(M, rcond=1e-10)
    RX = np.stack([np.add.reduceat(P[:, j:j + 1] * Xs, st, axis=0) for j in range(3)], 1)      # parts x 3 x r
    Rr = np.add.reduceat(P * r[:, None], st, axis=0)                        # parts x 3
    WX = Minv @ RX                                                          # parts x 3 x r
    Wr = np.einsum("kij,kj->ki", Minv, Rr)
    pos = np.searchsorted(present, gs)                                      # row -> index of its part
    Xres = Xs - np.einsum("nj,njr->nr", P, WX[pos])
    rres = r - np.einsum("nj,nj->n", P, Wr[pos])
    num = rres @ Xres
    den = rres @ rres
    v = num / max(den, 1e-300)
    Jc = float(num @ num / max(den, 1e-300))
    numk = np.add.reduceat(rres[:, None] * Xres, st, axis=0)
    denk = np.add.reduceat(rres ** 2, st)
    ok = denk > 1e-12 * max(den, 1e-300)
    Jf = float(np.sum((numk[ok] ** 2).sum(1) / denk[ok]))
    return Jc, Jf, v


def kink_parts_dense(Xw, s, c, g, K):
    """Reference implementation of kink_parts by ordinary least squares."""
    r = np.maximum(s - c, 0.0)
    H = np.zeros((len(s), K)); H[np.arange(len(s)), g] = 1.0
    B = np.c_[H, H * s[:, None], H * (s ** 2)[:, None]]

    def gain(Fm):
        FX = Fm.T @ Xw
        Wt = np.linalg.lstsq(Fm.T @ Fm, FX, rcond=1e-10)[0]
        return Wt, float(np.sum(Wt * FX))
    _, e0 = gain(B)
    W1, e1 = gain(np.c_[B, r])
    _, e2 = gain(np.c_[B, H * r[:, None]])
    return e1 - e0, e2 - e0, W1[-1]


def peel_uniform(X, Xtest, max_folds, K=None, q_clean=1, m_try=4, z_min=8.0, truth=None, verbose=True, seed=0,
                 others=(), ops_out=None):
    """The four-step loop of peel_statistical with a different test in steps 3 and 4.

    Steps 1 and 2 (start directions, climbing the kink statistic) are unchanged.
    Step 3 scores each candidate by the held-out gain of a hinge that all parts
    of the slice share (kink_parts) and accepts the best one if that gain stands
    out from the same gain at random directions. Step 4 undoes only the common
    kink, written so that both sides move as little as possible: the hinge minus
    its straight-line part, which is two ordinary folds on the same hyperplane."""
    rng = np.random.default_rng(seed)
    X, Xtest = X.copy(), Xtest.copy()
    others = [o.copy() for o in others]
    found = []
    if K is None:                                        # as many parts as the held-out sample supports:
        K = max(20, len(Xtest) // 64)                    # a fold's kink survives any refinement, a change of mix does not
    for it in range(max_folds):
        t0 = time.time()
        mu, V, lam = whitener(X)
        W = V / np.sqrt(lam)
        A = V * np.sqrt(lam)
        Xw, Xt = (X - mu) @ W, (Xtest - mu) @ W
        N, r = Xw.shape
        S = np.zeros((r, r))
        for a in range(q_clean):
            M = (Xw * Xw[:, a:a + 1]).T @ Xw / N
            M[:q_clean, :] = 0; M[:, :q_clean] = 0
            S += M @ M
        ev, Ev = np.linalg.eigh(S); Ev = Ev[:, ::-1]
        Bfull = np.eye(r)[:, q_clean:]
        m0, s0 = placebo(Xw, rng, m=60, basis=Bfull)
        grid = np.linspace(-1.4, 1.4, 15)
        best = None
        for e in range(m_try):
            n0 = Ev[:, e]
            c0 = grid[np.argmax([kink(Xw, n0, cc)[0] for cc in grid])]
            n, c, J = climb(Xw, n0, c0, iters=100, basis=Bfull)
            n_amb = W @ n
            v = kink(Xw, n, c)[1]                       # plain kink vector, used only to define the parts
            for _ in range(2):                           # parts must not move under the shift that is finally undone
                u_dir = A @ v
                cent = kmeans(slice_position(X - mu, n_amb, u_dir), K, np.random.default_rng(seed + 7919 * it + e))
                g_tr = nearest(slice_position(X - mu, n_amb, u_dir), cent)
                Jc, Jf, v = kink_parts(Xw, Xw @ n, c, g_tr, K)
            g_te = nearest(slice_position(Xtest - mu, n_amb, u_dir), cent)
            Jc_te, Jf_te, _ = kink_parts(Xt, Xt @ n, c, g_te, K)
            if best is None or Jc_te > best["Jc_te"]:
                best = dict(Jc_te=Jc_te, n=n, c=c, v=v, g_te=g_te, share=Jc / max(Jf, 1e-300),
                            z_plain=(kink(Xt, n, c)[0] - m0) / s0)
        null = []
        for _ in range(40):
            g = Bfull @ (Bfull.T @ rng.normal(size=r))
            null.append(kink_parts(Xt, Xt @ unit(g), 0.0, best["g_te"], K)[0])
        z = (best["Jc_te"] - np.mean(null)) / np.std(null)
        n, c, v = best["n"], best["c"], best["v"]
        if z < z_min:
            if verbose:
                print(f"  round {it + 1}: best shared-kink z {z:.1f} < {z_min} (plain z of that candidate {best['z_plain']:.1f}, "
                      f"shared part of its kink {best['share']:.2f}): stop  [{time.time() - t0:.0f}s]", flush=True)
            found.append(dict(z=float(z), z_plain=float(best["z_plain"]), share=float(best["share"]), accepted=False))
            break
        n_amb = W @ n
        u_amb = A @ v
        cc = c + mu @ n_amb
        s = X @ n_amb - cc
        rl = np.maximum(s, 0.0)
        beta = float(np.cov(rl, s)[0, 1] / s.var())
        two = [(n_amb, cc, (1.0 - beta) * u_amb), (-n_amb, -cc, beta * u_amb)]
        for Z in [X, Xtest] + others:
            for nn, c2, uu in two:
                Z -= np.maximum(Z @ nn - c2, 0)[:, None] * uu
        if ops_out is not None:
            ops_out.extend(two)
        entry = dict(z=float(z), z_plain=float(best["z_plain"]), share=float(best["share"]), accepted=True,
                     n=n_amb / np.linalg.norm(n_amb), c=c)
        msg = ""
        if truth is not None:
            cos = np.abs(truth @ entry["n"])
            entry["fold"], entry["cos"] = int(np.argmax(cos)) + 1, float(cos.max())
            msg = f", nearest true fold {entry['fold']} (cos {entry['cos']:.3f})"
        entry["offsheet_sd"] = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(Xtest.T))[0], 0)))
        found.append(entry)
        if verbose:
            print(f"  round {it + 1}: shared-kink z {z:.0f} (plain z {best['z_plain']:.0f}, shared part {best['share']:.2f}){msg}; "
                  f"smallest held-out sd {entry['offsheet_sd']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    return (found, X, Xtest, others) if others else (found, X, Xtest)



# ============================================ peeling on evidence from the thin directions only
#
# On a flat sheet the density can be anything: clusters, heavy tails, edges. All
# of these bend slice means, but only inside the sheet. A fold is the one thing
# that puts structure into the directions in which the unfolded sheet has no
# extent. So the kink is searched for, and judged, only in the thinnest
# direction(s) of the data; the fitted hinge is then undone in all coordinates.

def peel_thin(X, Xtest, max_folds, q_clean=1, m_try=4, z_min=8.0, truth=None, verbose=True, seed=0,
              others=(), ops_out=None, flat_tol=1e-6):
    """The four-step loop of peel_statistical, with the kink statistic (climb,
    placebo and held-out score) computed on the q_clean thinnest whitened
    coordinates only. Stops when the thinnest direction is already flat."""
    rng = np.random.default_rng(seed)
    X, Xtest = X.copy(), Xtest.copy()
    others = [o.copy() for o in others]
    found = []
    for it in range(max_folds):
        t0 = time.time()
        lam_all = np.linalg.eigvalsh(np.cov(X.T))
        if lam_all[0] < flat_tol ** 2 * lam_all[-1]:
            if verbose:
                print(f"  round {it + 1}: thinnest direction already flat (sd {np.sqrt(max(lam_all[0], 0)):.1e}): stop", flush=True)
            break
        mu, V, lam = whitener(X)
        W = V / np.sqrt(lam)
        Xw, Xt = (X - mu) @ W, (Xtest - mu) @ W
        N, r = Xw.shape
        Yw, Yt = Xw[:, :q_clean], Xt[:, :q_clean]
        S = np.zeros((r, r))
        for a in range(q_clean):
            M = (Xw * Xw[:, a:a + 1]).T @ Xw / N
            M[:q_clean, :] = 0; M[:, :q_clean] = 0
            S += M @ M
        ev, Ev = np.linalg.eigh(S); Ev = Ev[:, ::-1]
        Bfull = np.eye(r)[:, q_clean:]
        m0, s0 = placebo(Xt, rng, m=60, basis=Bfull, Y=Yt)
        best = None
        grid = np.linspace(-1.4, 1.4, 15)
        for e in range(m_try):
            n0 = Ev[:, e]
            c0 = grid[np.argmax([kink(Xw, n0, cc, Y=Yw)[0] for cc in grid])]
            n, c, J = climb(Xw, n0, c0, iters=100, basis=Bfull, Y=Yw)
            zt = (kink(Xt, n, c, Y=Yt)[0] - m0) / s0
            if best is None or zt > best[0]:
                best = (zt, n, c)
        zt, n, c = best
        if zt < z_min:
            if verbose:
                print(f"  round {it + 1}: best held-out z {zt:.1f} < {z_min}: stop", flush=True)
            break
        v = kink(Xw, n, c)[1]                           # hinge in all coordinates, undone as before
        n_amb = W @ n
        u_amb = (V * np.sqrt(lam)) @ v
        for Z in [X, Xtest] + others:
            s = (Z - mu) @ n_amb
            Z -= np.maximum(s - c, 0)[:, None] * u_amb
        if ops_out is not None:
            ops_out.append((n_amb, c + mu @ n_amb, u_amb))
        entry = dict(z=float(zt), n=n_amb / np.linalg.norm(n_amb), c=c)
        msg = ""
        if truth is not None:
            cos = np.abs(truth @ entry["n"])
            entry["fold"], entry["cos"] = int(np.argmax(cos)) + 1, float(cos.max())
            msg = f", nearest true fold {entry['fold']} (cos {entry['cos']:.3f})"
        entry["offsheet_sd"] = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(Xtest.T))[0], 0)))
        found.append(entry)
        if verbose:
            print(f"  round {it + 1}: held-out z {zt:.0f}{msg}; smallest held-out sd {entry['offsheet_sd']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    return (found, X, Xtest, others) if others else (found, X, Xtest)


# ============================================ both remedies together, in the search as well as in the test
#
# A fold is read as a hinge in the thin direction(s) as a function of the
# position in the other (thick) directions:
#     thin  =  smooth background  +  relu(n . thick - c) * v .
# - Evidence is taken from the thin direction(s) only: density on the sheet
#   (clusters, heavy tails, edges) bends slice means inside the sheet, a fold is
#   what puts structure off it.
# - The background 1, s, s^2 is fitted separately in every cell of the sheet,
#   the hinge is common to all cells: a change in the mix of points along s is
#   absorbed by the cells, a fold is not.
# - The same statistic is climbed in step 2, scored on held-out data in step 3,
#   and its hinge is what step 4 undoes, in the thin direction(s) only. The part
#   of a shift that lies inside the sheet cannot be told from density and does
#   not change the support, so it is left alone.

class Cells:
    """Data sorted by cell, with what kink_cells needs for per-cell fits."""
    def __init__(self, Xw, Y, g):
        order = np.argsort(g, kind="stable")
        self.Xw, self.Y = Xw[order], Y[order]
        gs = g[order]
        present, self.st = np.unique(gs, return_index=True)
        self.ci = np.searchsorted(present, gs)
        self.g = gs


def kink_cells(C, n, c, grad=False):
    """Gain of one hinge relu(s - c), common to all cells, in the thin responses
    C.Y, on top of a background 1, s, s^2 fitted in every cell. Returns the gain,
    the kink vector (one entry per thin response) and optionally the gradient."""
    s = C.Xw @ n
    P = np.stack([np.ones_like(s), s, s * s], 1)
    act = s > c
    r = np.where(act, s - c, 0.0)
    M = np.add.reduceat((P[:, :, None] * P[:, None, :]).reshape(len(s), 9), C.st, axis=0).reshape(-1, 3, 3)
    Minv = np.linalg.pinv(M, rcond=1e-10)
    Wr = np.einsum("kij,kj->ki", Minv, np.add.reduceat(P * r[:, None], C.st, axis=0))
    Wri = Wr[C.ci]
    rres = r - np.einsum("nj,nj->n", P, Wri)
    den = max(float(rres @ rres), 1e-300)
    num = rres @ C.Y                                   # rres is orthogonal to the background in every cell
    v = num / den
    J = float(num @ num / den)
    if not grad:
        return J, v
    # The gradient of J equals that of the same statistic for the single response Y.v/|v|
    # (the other response directions have zero gain and zero slope at the fitted v).
    vn = float(np.linalg.norm(v))
    if vn < 1e-300:
        return J, v, np.zeros(C.Xw.shape[1]), 0.0
    y1 = (C.Y @ (v / vn))[:, None]
    v1 = np.array([vn])
    RY = np.stack([np.add.reduceat(P[:, j:j + 1] * y1, C.st, axis=0) for j in range(3)], 1)      # cells x 3 x 1
    WYi = (Minv @ RY)[C.ci]
    Yres = y1 - np.einsum("nj,njq->nq", P, WYi)
    R1 = Yres - rres[:, None] * v1
    d0 = WYi[:, 1, :] + 2 * s[:, None] * WYi[:, 2, :]
    W1i = WYi - Wri[:, :, None] * v1[None, None, :]
    d1 = W1i[:, 1, :] + 2 * s[:, None] * W1i[:, 2, :] + act[:, None] * v1[None, :]
    g0 = -2 * np.sum(Yres * d0, 1)
    g1 = -2 * np.sum(R1 * d1, 1)
    gn = C.Xw.T @ (g0 - g1)
    gc = -2 * float(np.sum((R1 @ v1)[act]))
    return J, v, gn, gc
    R1 = Yres - rres[:, None] * v
    d0 = WYi[:, 1, :] + 2 * s[:, None] * WYi[:, 2, :]
    W1i = WYi - Wri[:, :, None] * v[None, None, :]
    d1 = W1i[:, 1, :] + 2 * s[:, None] * W1i[:, 2, :] + act[:, None] * v[None, :]
    g0 = -2 * np.sum(Yres * d0, 1)
    g1 = -2 * np.sum(R1 * d1, 1)
    gn = C.Xw.T @ (g0 - g1)
    gc = -2 * float(np.sum((R1 @ v)[act]))
    return J, v, gn, gc


def climb_cells(C, n0, c0, q, iters=100):
    """Gradient ascent on kink_cells over unit normals in the thick coordinates and over c."""
    n = n0.copy(); n[:q] = 0; n = unit(n); c = c0; step = 0.1
    J, v, gn, gc = kink_cells(C, n, c, grad=True)
    for _ in range(iters):
        gn = gn.copy(); gn[:q] = 0
        gt = gn - (gn @ n) * n
        gnorm = np.sqrt(gt @ gt + gc * gc)
        if gnorm < 1e-12:
            break
        moved = False
        while step > 1e-6:
            n2 = unit(n + step * gt / gnorm)
            c2 = float(np.clip(c + step * gc / gnorm, -1.6, 1.6))
            J2, v2, gn2, gc2 = kink_cells(C, n2, c2, grad=True)
            if J2 > J:
                n, c, J, v, gn, gc = n2, c2, J2, v2, gn2, gc2
                step *= 1.5; moved = True
                break
            step *= 0.5
        if not moved:
            break
    return n, c, J


def peel_sheet(X, Xtest, max_folds, q=1, K=None, m_try=4, z_min=8.0, truth=None, verbose=True, seed=0,
               others=(), ops_out=None, flat_tol=1e-6, probe=None):
    """Four-step loop on the statistic kink_cells (see the comment above).

    q: number of thin directions (lowest-variance directions of the current data).
    probe: optional list of (n_amb, c) hyperplanes; in round 1 their held-out z is
    reported next to the candidates' (to tell a search failure from a failure of
    the statistic when the true folds are known)."""
    rng = np.random.default_rng(seed)
    X, Xtest = X.copy(), Xtest.copy()
    others = [o.copy() for o in others]
    found = []
    if K is None:
        K = max(20, len(Xtest) // 64)
    for it in range(max_folds):
        t0 = time.time()
        lam_all = np.linalg.eigvalsh(np.cov(X.T))
        if lam_all[q - 1] < flat_tol ** 2 * lam_all[-1]:
            if verbose:
                print(f"  round {it + 1}: thin direction already flat (sd {np.sqrt(max(lam_all[q - 1], 0)):.1e}): stop", flush=True)
            break
        mu, V, lam = whitener(X)
        W = V / np.sqrt(lam)
        Xw, Xt = (X - mu) @ W, (Xtest - mu) @ W
        N, r = Xw.shape
        # cells of the sheet: k-means on the thick coordinates in their own units
        Tk, Tt = (X - mu) @ V[:, q:], (Xtest - mu) @ V[:, q:]
        Yw, Yt = Xw[:, :q], Xt[:, :q]
        C = Cells(Xw, Yw, nearest(Tk, kmeans(Tk, K, np.random.default_rng(seed + 7919 * it), iters=6, sub=12000)))

        def cells_along(nrm, sd_):
            """Cells of the position within the slice: k-means on the thick coordinates with the
            component along the normal removed, so every cell runs the whole way along the normal.
            (A cell that is short along the normal lets its own parabola absorb the hinge.)"""
            nt = V[:, q:].T @ (W @ nrm); nt = nt / np.linalg.norm(nt)
            A_, B_ = Tk - np.outer(Tk @ nt, nt), Tt - np.outer(Tt @ nt, nt)
            cent = kmeans(A_, K, np.random.default_rng(sd_), iters=6, sub=12000)
            return Cells(Xw, Yw, nearest(A_, cent)), Cells(Xt, Yt, nearest(B_, cent))

        def zscore(Ct_, nrm, c_):
            null = []
            for _ in range(40):
                gdir = rng.normal(size=r); gdir[:q] = 0
                null.append(kink_cells(Ct_, unit(gdir), 0.0)[0])
            return (kink_cells(Ct_, nrm, c_)[0] - np.mean(null)) / np.std(null)
        # start directions: third moments (thin x thick x thick) within cells
        Yc = C.Y - (np.add.reduceat(C.Y, C.st, axis=0) / np.diff(np.r_[C.st, N])[:, None])[C.ci]
        Xc = C.Xw - (np.add.reduceat(C.Xw, C.st, axis=0) / np.diff(np.r_[C.st, N])[:, None])[C.ci]
        S = np.zeros((r, r))
        Tc = Xc[:, q:]                                   # all points: subsampling here loses folds that sit under noise
        for a in range(q):
            M = (Tc * Yc[:, a:a + 1]).T @ Tc / N
            S[q:, q:] += M @ M
        Ev = np.linalg.eigh(S)[1][:, ::-1]
        grid = np.linspace(-1.4, 1.4, 15)
        best = None; zs = []
        for e in range(min(4 * m_try, r - q)):
            if e >= m_try and best[0] >= z_min:           # extra starts only before giving up
                break
            n0 = Ev[:, e].copy(); n0[:q] = 0; n0 = unit(n0)
            Cn, Ctn = cells_along(n0, seed + 7919 * it + 31 * e + 1)
            c0 = grid[np.argmax([kink_cells(Cn, n0, cc)[0] for cc in grid])]
            n, c, J = climb_cells(Cn, n0, c0, q)
            Cn, Ctn = cells_along(n, seed + 7919 * it + 31 * e + 2)      # cells follow the climbed normal
            # J over c has two peaks (the hinge minus its parabola looks similar on either side);
            # the peak picked at the rough start may be the lower one, so scan c again here
            cs = np.r_[c, grid]
            c = float(cs[np.argmax([kink_cells(Cn, n, cc)[0] for cc in cs])])
            n, c, J = climb_cells(Cn, n, c, q, iters=30)
            zt = zscore(Ctn, n, c)
            zs.append(zt)
            if best is None or zt > best[0]:
                best = (zt, n, c, Cn)
        if probe is not None and it == 0:
            zp = []
            for na, ca in probe:
                nw = (V.T @ na) * np.sqrt(lam); sc = np.linalg.norm(nw[q:]); nw[:q] = 0
                zp.append(zscore(cells_along(nw / sc, seed + 5)[1], nw / sc, (ca - na @ mu) / sc))
            print("   round 1, held-out z at the given hyperplanes:", np.round(zp, 0), "| at the climbed candidates:", np.round(zs, 0), flush=True)
        zt, n, c, Cn = best
        if zt < z_min:
            if verbose:
                print(f"  round {it + 1}: best held-out z {zt:.1f} < {z_min}: stop  [{time.time() - t0:.0f}s]", flush=True)
            break
        v = kink_cells(Cn, n, c)[1]                      # hinge in the thin responses (whitened units)
        n_amb = W @ n
        u_amb = (V[:, :q] * np.sqrt(lam[:q])) @ v        # shift: thin direction(s) only
        cc = c + mu @ n_amb
        s = X @ n_amb - cc
        rl = np.maximum(s, 0.0)
        beta = float(np.cov(rl, s)[0, 1] / s.var())
        two = [(n_amb, cc, (1.0 - beta) * u_amb), (-n_amb, -cc, beta * u_amb)]
        for Z in [X, Xtest] + others:
            for nn, c2, uu in two:
                Z -= np.maximum(Z @ nn - c2, 0)[:, None] * uu
        if ops_out is not None:
            ops_out.extend(two)
        entry = dict(z=float(zt), n=n_amb / np.linalg.norm(n_amb), c=c)
        msg = ""
        if truth is not None:
            cos = np.abs(truth @ entry["n"])
            entry["fold"], entry["cos"] = int(np.argmax(cos)) + 1, float(cos.max())
            msg = f", nearest true fold {entry['fold']} (cos {entry['cos']:.3f})"
        entry["offsheet_sd"] = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(Xtest.T))[0], 0)))
        found.append(entry)
        if verbose:
            print(f"  round {it + 1}: held-out z {zt:.0f}{msg}; smallest held-out sd {entry['offsheet_sd']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    return (found, X, Xtest, others) if others else (found, X, Xtest)


# ============================================ is an accepted bend a crease or a smooth curve?

def crease_profile(X, Xtest, ops, q, rounds=None, widths=(0.0, 0.1, 0.2, 0.4, 0.8, 1.6), K=None, seed=0):
    """Replay the recorded operations of peel_sheet (two per round) and, before
    each round is undone, refit its bend with a hinge rounded over a width w
    (softplus; w in standard deviations of the slice coordinate, 0 = crease).
    The offset is refitted on X for every width, the gain is measured on Xtest.
    A crease keeps its best gain at small w however large the sample; a smooth
    curve prefers a wide one. Returns (round, gains per width) rows."""
    X, Xtest = X.copy(), Xtest.copy()
    K = K or max(20, len(Xtest) // 64)
    T = len(ops) // 2
    rounds = range(T) if rounds is None else rounds
    want, out = set(rounds), []

    def soft(t, w):
        return np.maximum(t, 0.0) if w == 0 else w * np.logaddexp(0.0, t / w)

    def gain(C, s, r):
        P = np.stack([np.ones_like(s), s, s * s], 1)
        M = np.add.reduceat((P[:, :, None] * P[:, None, :]).reshape(len(s), 9), C.st, axis=0).reshape(-1, 3, 3)
        Wr = np.einsum("kij,kj->ki", np.linalg.pinv(M, rcond=1e-10), np.add.reduceat(P * r[:, None], C.st, axis=0))
        rres = r - np.einsum("nj,nj->n", P, Wr[C.ci])
        num = rres @ C.Y
        return float(num @ num / max(rres @ rres, 1e-300))
    for t in range(T):
        if t in want:
            n_amb, cc, _ = ops[2 * t]
            mu, V, lam = whitener(X)
            W = V / np.sqrt(lam)
            Xw, Xt = (X - mu) @ W, (Xtest - mu) @ W
            n = (V.T @ n_amb) * np.sqrt(lam); sc = np.linalg.norm(n); n = n / sc
            c = (cc - mu @ n_amb) / sc
            Tk, Tt = (X - mu) @ V[:, q:], (Xtest - mu) @ V[:, q:]
            nt = V[:, q:].T @ (W @ n); nt = nt / np.linalg.norm(nt)
            A_, B_ = Tk - np.outer(Tk @ nt, nt), Tt - np.outer(Tt @ nt, nt)
            cent = kmeans(A_, K, np.random.default_rng(seed + t), iters=6, sub=12000)
            C, Ct = Cells(Xw, Xw[:, :q], nearest(A_, cent)), Cells(Xt, Xt[:, :q], nearest(B_, cent))
            s, st = C.Xw @ n, Ct.Xw @ n
            row = []
            for w in widths:
                cs = c + np.linspace(-0.6, 0.6, 13)
                cb = cs[np.argmax([gain(C, s, soft(s - x, w)) for x in cs])]
                row.append(gain(Ct, st, soft(st - cb, w)))
            out.append((t, np.array(row)))
        for nn, c2, uu in ops[2 * t:2 * t + 2]:
            for Z in (X, Xtest):
                Z -= np.maximum(Z @ nn - c2, 0)[:, None] * uu
    return out
