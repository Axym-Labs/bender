#!/usr/bin/env python3
"""
Flatten MNIST with folds: one-layer unfolding of codimension r.

Model (the assumption: every fold normal is perpendicular to every shift).
All shifts lie in an r-dimensional subspace V (orthonormal columns), all fold
normals are perpendicular to V. Then the data is modelled as a graph over a
d = D - r dimensional flat:
    V^T x  =  sum_j A_j relu(n_j . x - c_j)  +  L^T P x  +  b,
with P = I - V V^T, n_j ⟂ V, A_j in R^r. The unfolding
    y = x - V (phi(x) - b)
is exactly invertible (phi ignores the V coordinates) and puts every point
the model fits onto the flat V^T y = b.

With no units this is the best linear flat, i.e. PCA. The test is whether
fold units flatten held-out digits better than PCA does at the same d.

Defaults: both the normals and the shift subspace V are learned, starting
from PCA (normals in the top directions, V in the least-variance ones). The
constraint n_j ⟂ V is soft during training (penalty lam * sum |V^T n_j|^2 /
|n_j|^2 acting on both) and exact afterwards (normals projected ⟂ V). Adam
keeps one second-moment estimate per vector (each normal, each column of V)
rather than per entry; per-entry normalisation makes noise-dominated entries
of V random-walk and rotates the flat away from where it should be.

The off-flat error is measured along V while the in-flat coordinates are
left untouched. Re-choosing the flat by PCA after unfolding would reward
stretching the data with shears instead of unfolding it.
For reference, nearest-neighbour regression from the same d coordinates
removes about 49% of PCA's off-flat variance at d = 10 and d = 30.

Training is plain gradient descent (Adam), as in fold_unscramble_samples.py:
leaky ReLU slope annealed from 0.1 to 0, and a proximal group-L1 step on each
unit's shift vector A_j so that unneeded units switch off.

Data: MNIST idx files, pixels / 255, projected onto the top D principal
components of the training set (PCA fitted on training images only).

Usage:
    python mnist_unfold.py DATA_DIR                    # d = 10 and 30
    python mnist_unfold.py DATA_DIR --flat 20 --units 200 --iters 30000
"""
import argparse
import os
import time

import numpy as np


def load_idx_images(path):
    with open(path, "rb") as f:
        raw = f.read()
    magic, n, h, w = np.frombuffer(raw[:16], dtype=">u4")
    if magic != 2051:
        raise ValueError(f"{path}: not an idx3 image file")
    return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, h * w)


class MultiUnfold:
    params = ["V", "N", "c", "A", "L", "b"]
    VEC_AXIS = {"N": 1, "A": 1, "V": 0, "L": 0}    # rows of N, A; columns of V, L

    def __init__(self, X, k, r, rng):
        D = X.shape[1]
        Xc = X - X.mean(axis=0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.V = Vt[D - r:].T.copy()                 # start: least-variance PCA directions
        P = np.eye(D) - self.V @ self.V.T
        N = rng.normal(size=(k, D)) @ P
        self.N = N / np.linalg.norm(N, axis=1, keepdims=True)
        self.c = np.einsum("ij,ij->i", self.N, X[rng.integers(len(X), size=k)])
        self.A = rng.normal(scale=1e-3, size=(k, r))
        Z = X @ self.V
        Xp = X @ P
        sol = np.linalg.lstsq(np.c_[Xp, np.ones(len(X))], Z, rcond=None)[0]
        self.L = P @ sol[:-1]
        self.b = sol[-1]
        self.leak = 0.0
        self.learn_V = False     # V fixed at PCA's least-variance subspace
        self.penalty = None      # None: normals projected ⟂ V; float: soft penalty
        self.vec_adam = False    # Adam second moment per vector instead of per entry
        self.nudge = 0.0         # soft reward mu * |P_top V|^2 / r (top PCA directions)
        self.top = None          # basis of the top PCA subspace (D x d), for the nudge
        self.m1 = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.m2 = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def cast(self, dtype):
        for p in self.params:
            setattr(self, p, getattr(self, p).astype(dtype))
            self.m1[p] = self.m1[p].astype(dtype)
            self.m2[p] = self.m2[p].astype(dtype)

    def _proj(self):
        V = self.V
        Nt = self.N if self.penalty is not None else self.N - (self.N @ V) @ V.T
        Lt = self.L - V @ (V.T @ self.L)
        return Nt, Lt

    def phi(self, X):
        Nt, Lt = self._proj()
        Z = X @ Nt.T - self.c
        H = np.where(Z > 0, Z, self.leak * Z)
        return H @ self.A + X @ Lt + self.b

    def residual(self, X):
        return X @ self.V - self.phi(X)

    def unfold(self, X):
        return X - (self.phi(X) - self.b) @ self.V.T

    def grads(self, X):
        V = self.V
        Nt, Lt = self._proj()
        Z = X @ Nt.T - self.c
        slope = np.where(Z > 0, 1.0, self.leak).astype(X.dtype)
        H = Z * slope
        R = X @ V - (H @ self.A + X @ Lt + self.b)
        B = len(X)
        g = 2 * R / B                                   # dLoss/d(X V)
        G = {"A": -(H.T @ g), "b": -g.sum(axis=0)}
        dZ = -(g @ self.A.T) * slope
        G["c"] = -dZ.sum(axis=0)
        GNt = dZ.T @ X
        GLt = -(X.T @ g)
        G["L"] = GLt - V @ (V.T @ GLt)
        GV = X.T @ g
        GV -= GLt @ (self.L.T @ V) + self.L @ (GLt.T @ V)
        loss = np.mean(np.sum(R ** 2, axis=1))
        if self.penalty is None:                     # hard: normals projected ⟂ V
            G["N"] = GNt - (GNt @ V) @ V.T
            GV -= self.N.T @ (GNt @ V) + GNt.T @ (self.N @ V)
        else:                                        # soft: lam * sum |V^T n_j|^2/|n_j|^2
            lam = self.penalty
            nn = np.sum(self.N ** 2, axis=1)
            NV = self.N @ V
            cos2 = np.sum(NV ** 2, axis=1) / nn
            G["N"] = GNt + 2 * lam * ((NV @ V.T) / nn[:, None] - (cos2 / nn)[:, None] * self.N)
            GV += 2 * lam * (self.N / nn[:, None]).T @ NV
            loss = loss + lam * cos2.sum()
        if self.nudge and self.top is not None:      # pull V toward the top PCA subspace
            TV = self.top.T @ V
            GV -= (2 * self.nudge / V.shape[1]) * (self.top @ TV)
            loss = loss - self.nudge * np.sum(TV ** 2) / V.shape[1]
        G["V"] = GV
        return G, loss

    def step(self, X, lr):
        G, loss = self.grads(X)
        self.t += 1
        b1, b2 = 0.9, 0.999
        for p in self.params:
            if p == "V" and not self.learn_V:
                continue
            self.m1[p] = b1 * self.m1[p] + (1 - b1) * G[p]
            self.m2[p] = b2 * self.m2[p] + (1 - b2) * G[p] ** 2
            mh = self.m1[p] / (1 - b1 ** self.t)
            vh = self.m2[p] / (1 - b2 ** self.t)
            if self.vec_adam and p in self.VEC_AXIS:  # one scale per normal / per column
                vh = vh.mean(axis=self.VEC_AXIS[p], keepdims=True)
            setattr(self, p, getattr(self, p) - lr * mh / (np.sqrt(vh) + 1e-12))
        if self.learn_V:
            Q, Rq = np.linalg.qr(self.V)                # back onto orthonormal V
            self.V = (Q * np.sign(np.diag(Rq))).astype(self.V.dtype)
        return loss


def finalize(model):
    """Project the normals exactly ⟂ V and switch to the hard constraint."""
    V = model.V
    model.N = model.N - (model.N @ V) @ V.T
    model.penalty = None
    return model


def train(Xtr, k, r, rng, iters, batch=1024, lr=1e-2, leak0=0.1, l1=1e-5,
          learn_V=False, penalty=None, vec_adam=False, dtype=np.float32):
    """Adam on the units and the linear term. V (the shift subspace) stays at
    PCA's least-variance subspace unless learn_V: Adam moves every parameter
    by about lr per step however small its gradient, so a learned V drifts,
    rotates the flat away from the best linear flat and leaves the units
    chasing moving inputs (on MNIST: 1% instead of ~42% improvement at d=10)."""
    model = MultiUnfold(Xtr[:20000].astype(np.float64), k, r, rng)
    model.learn_V = learn_V
    model.penalty = penalty
    model.vec_adam = vec_adam
    model.cast(dtype)
    Xs = Xtr.astype(dtype)
    for it in range(iters):
        model.leak = leak0 * max(0.0, 1 - it / (0.7 * iters))
        lr_t = dtype(lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-5)
        model.step(Xs[rng.integers(len(Xs), size=batch)], lr_t)
        if l1 and k:
            vh = model.m2["A"] / (1 - 0.999 ** model.t)
            thr = l1 * lr_t / (np.sqrt(vh.mean(axis=1)) + 1e-12)
            nrm = np.linalg.norm(model.A, axis=1)
            model.A *= (np.maximum(nrm - thr, 0) / (nrm + 1e-30))[:, None].astype(dtype)
    model.leak = 0.0
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="folder with the MNIST idx files")
    ap.add_argument("--pca", type=int, default=100, help="ambient dimension D")
    ap.add_argument("--flat", type=int, nargs="+", default=[10, 30, 50], help="flat dimension d")
    ap.add_argument("--units", type=int, default=200)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed-v", action="store_true",
                    help="keep the shift subspace V at its PCA start")
    ap.add_argument("--penalty", type=float, default=10.0,
                    help="soft constraint lam*sum|V^T n|^2 during training; 0 = hard "
                         "projection. Normals are projected ⟂ V after training either way")
    a = ap.parse_args()

    tr = load_idx_images(os.path.join(a.data, "train-images.idx3-ubyte")) / 255.0
    te = load_idx_images(os.path.join(a.data, "t10k-images.idx3-ubyte")) / 255.0
    mu = tr.mean(axis=0)
    _, s, Vt = np.linalg.svd(tr - mu, full_matrices=False)
    B = Vt[: a.pca].T
    Xtr, Xte = (tr - mu) @ B, (te - mu) @ B
    scale = np.sqrt(np.mean(Xtr.var(axis=0)))
    Xtr, Xte = Xtr / scale, Xte / scale
    kept = np.sum(s[: a.pca] ** 2) / np.sum(s ** 2)
    total = np.mean(np.sum((Xte - Xte.mean(axis=0)) ** 2, axis=1))
    print(f"MNIST: {len(Xtr)} train / {len(Xte)} test, top {a.pca} principal components "
          f"({kept:.1%} of pixel variance)\n")
    print(f"{'flat d':>6} {'PCA off-flat':>13} {'folds off-flat':>15} {'reduction':>10} "
          f"{'units on':>9} {'time s':>7}")
    for d in a.flat:
        r = a.pca - d
        rng = np.random.default_rng(a.seed)
        lin = MultiUnfold(Xtr[:20000], 0, r, rng)       # PCA flat (no units)
        lin_ms = np.mean(np.sum(lin.residual(Xte) ** 2, axis=1))
        t0 = time.time()
        m = finalize(train(Xtr, a.units, r, rng, a.iters, learn_V=not a.fixed_v,
                           penalty=a.penalty or None, vec_adam=True))
        R = m.residual(Xte.astype(np.float32)).astype(np.float64)
        ms = np.mean(np.sum(R ** 2, axis=1))
        on = int(np.sum(np.linalg.norm(m.A, axis=1) > 0))
        print(f"{d:>6} {lin_ms / total:>13.1%} {ms / total:>15.1%} {1 - ms / lin_ms:>10.1%} "
              f"{on:>9} {time.time() - t0:>7.0f}", flush=True)
    print("\noff-flat: held-out variance left off the d-dimensional flat, as a share "
          "of the\nheld-out variance in the PCA space. reduction: how much of PCA's "
          "off-flat variance\nthe folds remove.")


if __name__ == "__main__":
    main()
