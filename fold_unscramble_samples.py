#!/usr/bin/env python3
"""
Unscramble a folded hyperplane in high dimension from point samples.

Folds: F(p) = p + relu(n.p - c) u with n.u = 0. A patch [-2, 2]^(D-1) of a
hyperplane in R^D is folded k times and sampled.

Assumption (eps = 0): every fold normal is perpendicular to every fold shift
(all normals in a subspace N, all shifts in U, N ⟂ U). Then no fold moves any
crease coordinate n.x, the folds commute, and the folded surface is
    x = x0 + sum_j relu(n_j.x0 - c_j) u_j,
with the exact inverse being one layer: x0 = x - sum_j relu(n_j.x - c_j) u_j.
eps > 0 tilts the shifts out of U by that fraction (eps = 1: ordinary random
folds, applied in sequence, no assumption).

Learner (one layer): under the assumption, for the unit vector v along the part
of the sheet's normal that lies in U, the coordinate v.x is a one-hidden-layer
ReLU function of the coordinates perpendicular to v:
    v.x = sum_j a_j relu(n_j.x - c_j) + l.x + b,   n_j ⟂ v, l ⟂ v.
We learn v, n_j, c_j, a_j, l, b by gradient descent (Adam) on samples and
unfold by shifting each point along v:
    y = x - v (phi(x) - b),
which is exactly invertible (phi ignores the v coordinate) and puts every
point the model fits onto the hyperplane v.y = b.

Metric: how far held-out unfolded points are from a hyperplane (smallest
principal standard deviation), relative to the same for the folded data.
Folds that slide points within the sheet don't change the support's
flatness and can't be seen from it, so they are not scored.

Usage:
    python fold_unscramble_samples.py                  # target folds, D=100, 100 folds
    python fold_unscramble_samples.py --eps 0 0.3 1 --units 100 200
"""
import argparse
import time

import numpy as np


def unit(v):
    return v / np.linalg.norm(v)


# ================================================================ data
def make_folds(D, k, eps, rng, smin=0.1, smax=0.5, n_dim=None):
    """Folds, base-sheet sampler, and the true base normal."""
    d = D - 1
    a = rng.uniform(-0.4, 0.4, size=d)
    w0 = unit(np.r_[-a, 1.0])

    def base(N):
        t = rng.uniform(-2, 2, size=(N, d))
        return np.c_[t, t @ a]

    n_dim = n_dim or D // 2
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    QN, QU = Q[:, :n_dim], Q[:, n_dim:]           # normal / shift subspaces

    pool = base(4000)
    folds = []
    for _ in range(k):
        if eps < 1:
            n = unit(QN @ rng.normal(size=n_dim))
        else:
            n = unit(rng.normal(size=D))
        uU = unit(QU @ rng.normal(size=D - n_dim))
        ua = rng.normal(size=D)
        ua = unit(ua - (ua @ n) * n)
        u = unit((1 - eps) * uU + eps * ua) if eps < 1 else ua
        u = unit(u - (u @ n) * n) * rng.uniform(smin, smax)
        c = n @ pool[rng.integers(len(pool))]      # crease cuts the sheet
        pool = pool + np.maximum(pool @ n - c, 0)[:, None] * u
        folds.append((n, c, u))

    def sample(N):
        X0 = base(N)
        X = X0.copy()
        for n, c, u in folds:                      # sequential = exact
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X0, X

    sample.QN, sample.QU, sample.w0 = QN, QU, w0
    return folds, sample, w0


def off_plane_sd(Y):
    """Smallest principal standard deviation: distance from a hyperplane."""
    Yc = Y - Y.mean(axis=0)
    return np.linalg.svd(Yc, compute_uv=False)[-1] / np.sqrt(len(Y))


# ============================================================== learner
class OneLayerUnfold:
    def __init__(self, X, m, rng):
        D = X.shape[1]
        Xc = X - X.mean(axis=0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.v = Vt[-1].copy()                      # start: sheet normal
        N = rng.normal(size=(m, D))
        N -= np.outer(N @ self.v, self.v)
        self.N = N / np.linalg.norm(N, axis=1, keepdims=True)
        self.c = np.einsum("ij,ij->i", self.N, X[rng.integers(len(X), size=m)])
        self.a = rng.normal(scale=1e-3, size=m)
        z = X @ self.v
        P = X - np.outer(z, self.v)
        A = np.c_[P, np.ones(len(X))]
        sol = np.linalg.lstsq(A, z, rcond=None)[0]
        self.l, self.b = sol[:-1] - (sol[:-1] @ self.v) * self.v, sol[-1]
        self.params = ["v", "N", "c", "a", "l", "b"]
        self.leak = 0.0          # ReLU slope for negative inputs (annealed to 0)
        self.lr_mult = {}        # per-parameter learning-rate multipliers
        self.m1 = {p: np.zeros_like(np.asarray(getattr(self, p), float)) for p in self.params}
        self.m2 = {p: np.zeros_like(np.asarray(getattr(self, p), float)) for p in self.params}
        self.t = 0

    def _proj(self):
        v = self.v
        Nt = self.N - np.outer(self.N @ v, v)
        lt = self.l - (self.l @ v) * v
        return Nt, lt

    def phi(self, X):
        Nt, lt = self._proj()
        A = X @ Nt.T - self.c
        H = np.where(A > 0, A, self.leak * A)
        return H @ self.a + X @ lt + self.b

    def unfold(self, X):
        return X - np.outer(self.phi(X) - self.b, self.v)

    def residual(self, X):
        return X @ self.v - self.phi(X)

    def step(self, X, lr):
        v = self.v
        Nt, lt = self._proj()
        A = X @ Nt.T - self.c
        mask = np.where(A > 0, 1.0, self.leak).astype(X.dtype)   # ReLU slope
        H = A * mask
        r = X @ v - (H @ self.a + X @ lt + self.b)
        B = len(X)
        g = 2 * r / B                                # dL/dr
        gphi = -g
        G = {}
        G["a"] = H.T @ gphi
        G["b"] = gphi.sum()
        Mg = mask * (gphi[:, None] * self.a[None, :])  # dL/dA
        G["c"] = -Mg.sum(axis=0)
        GNt = Mg.T @ X
        Glt = X.T @ gphi
        G["N"] = GNt - np.outer(GNt @ v, v)
        G["l"] = Glt - (Glt @ v) * v
        Gv = X.T @ g                                 # from z = X v
        Gv += -self.N.T @ (GNt @ v) - GNt.T @ (self.N @ v)
        Gv += -self.l * (Glt @ v) - Glt * (self.l @ v)
        G["v"] = Gv - (Gv @ v) * v
        # Adam
        self.t += 1
        b1, b2 = 0.9, 0.999
        for p in self.params:
            self.m1[p] = b1 * self.m1[p] + (1 - b1) * G[p]
            self.m2[p] = b2 * self.m2[p] + (1 - b2) * G[p] ** 2
            mh = self.m1[p] / (1 - b1 ** self.t)
            vh = self.m2[p] / (1 - b2 ** self.t)
            step = lr * self.lr_mult.get(p, 1.0) * mh / (np.sqrt(vh) + 1e-12)
            setattr(self, p, getattr(self, p) - (step if np.ndim(step) else float(step)))
        self.v = unit(self.v)
        return np.mean(r ** 2)


def train(Xtr, m, rng, iters, batch=1024, lr=1e-2, leak0=0.1, l1=1e-5,
          dtype=np.float32):
    """Plain gradient descent (Adam, cosine learning-rate decay), with three
    safeguards that keep it a single method:
      - leaky ReLU slope annealed from leak0 to 0 over the first 70% of
        training, so units whose crease leaves the data still get gradient;
        the final model is exactly the fold model;
      - proximal L1 step on the output weights a, so units that are not
        needed switch off and the unit count can exceed the fold count.
    Keep m * (D + 1) well below the number of samples: each sample gives one
    equation, and with as many parameters as equations the fit is
    underdetermined and finds phantom creases."""
    model = OneLayerUnfold(Xtr[:20000], m, rng)
    for p in model.params:
        val = getattr(model, p)
        setattr(model, p, np.asarray(val, dtype) if np.ndim(val) else dtype(val))
        model.m1[p] = np.asarray(model.m1[p], dtype)
        model.m2[p] = np.asarray(model.m2[p], dtype)
    Xs = Xtr.astype(dtype)
    for it in range(iters):
        model.leak = leak0 * max(0.0, 1 - it / (0.7 * iters))
        lr_t = dtype(lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-5)
        idx = rng.integers(len(Xs), size=batch)
        model.step(Xs[idx], lr_t)
        if l1:
            vh = model.m2["a"] / (1 - 0.999 ** model.t)
            thr = l1 * lr_t / (np.sqrt(vh) + 1e-12)
            model.a = (np.sign(model.a) * np.maximum(np.abs(model.a) - thr, 0)).astype(dtype)
    model.leak = 0.0
    return model


def match_folds(model, folds):
    """For each true fold, the best |cosine| between its normal and a learned
    crease normal (meaningful only under the assumption)."""
    Nt, _ = model._proj()
    Nt = Nt / np.linalg.norm(Nt, axis=1, keepdims=True)
    T = np.array([n for n, _, _ in folds])
    cos = np.abs(T @ Nt.T)
    return cos.max(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--folds", type=int, default=100)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0],
                    help="assumption violation; 0 = target folds (normals ⟂ shifts)")
    ap.add_argument("--units", type=int, nargs="+", default=[200],
                    help="units to fit; may exceed the (unknown) fold count")
    ap.add_argument("--train", type=int, default=40000)
    ap.add_argument("--test", type=int, default=10000)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--l1", type=float, default=1e-5, help="sparsity on output weights")
    ap.add_argument("--leak", type=float, default=0.1, help="initial leaky slope")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"D={a.dim}, {a.folds} folds, {a.train} training / {a.test} test samples\n")
    print(f"{'eps':>5} {'units':>5} {'off-plane sd':>12} {'vs folded':>10} "
          f"{'folds found':>11} {'units on':>8} {'time s':>7}")
    for eps in a.eps:
        rng = np.random.default_rng(a.seed)
        folds, sample, w0 = make_folds(a.dim, a.folds, eps, rng)
        _, Xtr = sample(a.train)
        X0te, Xte = sample(a.test)
        base_sd = off_plane_sd(Xte)
        print(f"{eps:>5.2f} {'--':>5} {base_sd:>12.2e} {'1.000':>10} {'':>11} {'':>7}"
              f"   (folded, no unfolding)")
        for m in a.units:
            t0 = time.time()
            if m == 0:
                model = train(Xtr, 1, rng, 1)          # linear part only
                model.a[:] = 0
            else:
                model = train(Xtr, m, rng, a.iters, leak0=a.leak, l1=a.l1)
            Y = model.unfold(Xte.astype(np.float32)).astype(np.float64)
            sd = off_plane_sd(Y)
            found = ""
            if eps == 0 and m > 0:
                best = match_folds(model, folds)
                found = f"{np.mean(best > 0.99) * 100:>5.0f}%"
            print(f"{eps:>5.2f} {m:>5} {sd:>12.2e} {sd / base_sd:>10.3f} "
                  f"{found:>11} {int(np.sum(model.a != 0)):>8} {time.time() - t0:>7.1f}", flush=True)
        print()
    print("off-plane sd: smallest principal standard deviation of the held-out "
          "points\n(after unfolding), i.e. their spread off the best hyperplane.\n"
          "folds found: share of true crease normals matched by a learned one "
          "with |cos| > 0.99.")


if __name__ == "__main__":
    main()
