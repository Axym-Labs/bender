#!/usr/bin/env python3
"""MNIST in pixel space: one forward-constructed block of folds + PCA against plain PCA.

    python run_mnist.py --flat 50 --folds 2000 --budget 80 --save d50.pt

Data: pixels / 255, centred, rotated into the principal directions of the fitting images. 50,000
training images fit the block, the other 10,000 are held out (reported only), the 10,000 test images are
only used for the numbers printed here.

Error: unfold, keep the top d principal directions of the unfolded data, fold back, compare with the
original points. Reported as a share of the test pixel variance. "Keeping the normal coordinates" is the
same error when the d normal coordinates are kept instead of the principal directions after unfolding.
"""
import argparse
import os
import time

import numpy as np
import torch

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
    ap.add_argument("--data", default=DATA); ap.add_argument("--flat", type=int, default=50, help="d, the dimension kept"); ap.add_argument("--folds", type=int, default=2000, help="folds in the block")
    ap.add_argument("--budget", type=int, default=80, help="search budget: number of steps; each turns all creases and refits all shifts"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=4, help="re-estimate both subspaces in every so many-th step; 0 stays at PCA's"); ap.add_argument("--every", type=int, default=20, help="report every so many steps"); ap.add_argument("--save")
    a = ap.parse_args(); d = a.flat; Xf, Xv, Xt, pix_total, pix_lost = load(a.data); Xf, Xv, Xt = FB.f64(Xf), FB.f64(Xv), FB.f64(Xt); tot = float(((Xt - Xt.mean(0)) ** 2).sum())
    pix = lambda e: (e * tot + pix_lost) / pix_total; pca = FB.Block(FB.centred(Xf), d).fit(torch.zeros(0, d, device=FB.dev), torch.zeros(0, device=FB.dev)); e0 = pix(pca.kept(Xt)); spent, last = 0.0, time.time()
    print(f"d = {d}; {a.folds} folds, search budget {a.budget}, subspaces every {a.updates} steps. PCA {e0:.4f}\n step folds  error   below PCA | keeping the normal coordinates: test  held out  fitting | dimensions shared with PCA's | time without reports", flush=True)

    def report(r, B):
        nonlocal spent, last
        torch.cuda.synchronize(); spent += time.time() - last
        if r % a.every == 0 or r == a.budget:
            e = pix(B.error(Xt)); print(f"{r:5d} {len(B.c):5d}  {e:.4f}  {e0 / e:.2f}      | {pix(B.kept(Xt)):37.4f}  {B.kept(Xv):.4f}    {B.kept(Xf):.4f}  | {float(((torch.linalg.qr(B.Vt)[0].T @ pca.Vt) ** 2).sum()):.1f} of {d}{'':17}| {spent:.1f} s", flush=True)
        last = time.time()
    torch.cuda.reset_peak_memory_stats(); last = time.time()
    B = FB.peel_block(Xf, a.folds, d, a.budget, a.updates, seed=a.seed, report=report)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    if a.save:
        torch.save(dict(N=B.N.cpu(), c=B.c.cpu(), W=B.W.cpu(), Vt=B.Vt.cpu(), sd=B.sd.cpu(), mu=B.mu.cpu(), budget=a.budget, updates=a.updates), a.save)


if __name__ == "__main__":
    main()
