#!/usr/bin/env python3
"""MNIST in pixel space: one forward-constructed block of folds against PCA.

    python run_mnist.py --flat 50 --folds 2000 --rounds 160 --save d50.pt

Data: pixels / 255, centred, rotated into the principal directions of the fitting images. 50,000
training images fit the block, the other 10,000 are held out (reported only), the 10,000 test images are
only used for the numbers printed here.

Error: encode every image as its nearest position on the folded sheet, rebuild it, compare. Share of the test pixel
variance that is lost. With no folds this is PCA with d components.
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
    ap.add_argument("--rounds", type=int, default=160, help="search budget"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--every", type=int, default=40, help="report every so many rounds"); ap.add_argument("--save")
    ap.add_argument("--gaussian", action="store_true", help="control: Gaussian points with the covariance of MNIST. They have no folds; what the block gains on PCA here, it gains by winding through the cloud")
    a = ap.parse_args(); Xf, Xv, Xt, pix_total, pix_lost = load(a.data); Xf, Xv, Xt = FB.f64(Xf), FB.f64(Xv), FB.f64(Xt); 
    if a.gaussian:
        g = torch.Generator(device=FB.dev).manual_seed(a.seed); lam, U = torch.linalg.eigh(torch.cov(Xf.T)); Xf, Xv, Xt = [torch.randn(len(Q), len(lam), generator=g, dtype=torch.float64, device=FB.dev) * lam.clamp(min=0).sqrt() @ U.T for Q in (Xf, Xv, Xt)]; pix_total, pix_lost = float(((Xt - Xt.mean(0)) ** 2).sum()), 0.0
    tot = float(((Xt - Xt.mean(0)) ** 2).sum()); pix = lambda e: (e * tot + pix_lost) / pix_total
    e0 = pix(FB.fit_block(Xf, 0, a.flat).error(Xt)); spent, last = 0.0, time.time(); print(f"d = {a.flat}, {a.folds} folds, {a.rounds} rounds. PCA {e0:.4f}\nround  test    below PCA  held out  fitting  time without reports", flush=True)

    def report(r, B):
        nonlocal spent, last
        torch.cuda.synchronize(); spent += time.time() - last
        if r % a.every == 0 or r == a.rounds:
            e = pix(B.error(Xt)); print(f"{r:5d}  {e:.4f}  {e0 / e:.2f}       {B.error(Xv):.4f}    {B.error(Xf):.4f}   {spent:.1f} s", flush=True)
        last = time.time()
    torch.cuda.reset_peak_memory_stats(); last = time.time(); B = FB.fit_block(Xf, a.folds, a.flat, a.rounds, a.seed, report)
    x = (Xt - B.mu).float(); print(f"many more passes in the encoder (20 x 8): test {pix(B.error(Xt, outer=20, inner=8)):.4f}; folding the unfolded test images back: largest pixel-coordinate error {float((B.fold(B.unfold(x)) - x).abs().max()):.1e}; peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    if a.save:
        torch.save({n: getattr(B, n).cpu() for n in ("N", "c", "b", "L", "V", "normal", "P", "mu")}, a.save)


if __name__ == "__main__":
    main()
