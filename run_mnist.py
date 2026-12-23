#!/usr/bin/env python3
"""MNIST in pixel space: one forward-constructed block of folds + PCA against plain PCA.

    python run_mnist.py --flat 50 --folds 2000 --budget 1 --save d50.pkl

Data: pixels / 255, centred, rotated into the principal directions of the fitting images. 50,000
training images fit the folds, the other 10,000 rank the candidates of a round, the 10,000 test images are only used for the numbers printed here. A round adds up to d
folds to the one block.

Error: unfold, keep the top d principal directions of the unfolded data, fold back, compare with the
original points. Reported as a share of the test pixel variance. "Keeping the normal coordinates" is the
same error when the d normal coordinates are kept instead of the principal directions after unfolding.
"""
import argparse
import os
import pickle
import time

import numpy as np

import fold_block as FB


DATA = os.path.expanduser("~/main/data/MNIST/raw")                 # the unzipped idx files


def load(data_dir=DATA):
    """Fitting, held-out and test images as coordinates in all principal directions of the 50,000 fitting
    images that have variance (709 of 784; the rotation loses nothing on them), the pixel variance of the
    test images, and the part of it outside those directions (lost for every method; about 1e-7 of it)."""
    def images(name):
        raw = open(os.path.join(data_dir, name), "rb").read()
        return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784) / 255.0
    tr, te = images("train-images-idx3-ubyte"), images("t10k-images-idx3-ubyte")
    perm = np.random.default_rng(0).permutation(len(tr)); mu = tr.mean(0)
    lam, V = np.linalg.eigh(np.cov(tr[perm[:50000]].T)); Vt = V.T[::-1]; pcs = int((lam > 1e-9 * lam[-1]).sum())
    Vt = Vt[:pcs] * np.sign(Vt[:pcs][np.arange(pcs), np.abs(Vt[:pcs]).argmax(1)])[:, None]     # fixed signs: they differ between BLAS builds
    Z, Zte = (tr - mu) @ Vt.T, (te - mu) @ Vt.T
    pix_total = np.sum((te - te.mean(0)) ** 2); pix_lost = np.sum((te - mu) ** 2) - np.sum(Zte ** 2)
    return Z[perm[:50000]], Z[perm[50000:]], Zte, pix_total, pix_lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA); ap.add_argument("--flat", type=int, default=50, help="d, the dimension kept")
    ap.add_argument("--folds", type=int, default=2000, help="folds in the block"); ap.add_argument("--budget", type=int, default=1, help="search budget: how often every fold is climbed again after a round")
    ap.add_argument("--updates", type=int, default=1, help="re-estimations of the two subspaces per round; 0 stays at PCA's")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--every", type=int, default=5, help="report the error every so many rounds"); ap.add_argument("--save")
    a = ap.parse_args(); d = a.flat; Xf, Xv, Xt, pix_total, pix_lost = load(a.data); Xt = FB.f64(Xt); tot = float(((Xt - Xt.mean(0)) ** 2).sum()); t0 = time.time()
    pix = lambda e: (e * tot + pix_lost) / pix_total; B = FB.Block(FB.f64(Xf), FB.f64(Xv), d); pca = B.Vt; none = (pca.new_zeros(0, d), pca.new_zeros(0)); e0 = pix(B.error(*none, Xt))
    print(f"d = {d}; {a.folds} folds, search budget {a.budget:g}, {a.updates} subspace updates per round\nround folds  error   times below PCA  keeping the normal coordinates  dimensions shared with PCA's   time\n  PCA     0  {e0:.4f}  1.00", flush=True)

    def report(r, B, N, c, steps):
        if r % a.every == 0 or len(c) >= a.folds:
            e = pix(B.error(N, c, Xt)); print(f"{r:5d} {len(c):5d}  {e:.4f}  {e0 / e:.2f}             {pix(B.kept(N, c, Xt)):.4f}                         {float(((B.Vt.T @ pca) ** 2).sum()):.1f} of {d}  {time.time() - t0:14.0f} s", flush=True)
    B, N, c = FB.peel_block(Xf, Xv, a.folds, d, budget=a.budget, updates=a.updates, seed=a.seed, report=report)
    if a.save:
        pickle.dump(dict(N=N.cpu().numpy(), c=c.cpu().numpy(), flat=d, budget=a.budget, updates=a.updates, normal=B.Vt.cpu().numpy(), sd=B.sd.cpu().numpy(), mu=B.mu.cpu().numpy()), open(a.save, "wb"))


if __name__ == "__main__":
    main()
