#!/usr/bin/env python3
"""MNIST in pixel space: one forward-constructed block of folds + PCA against plain PCA.

    python run_mnist.py --flat 50 --folds 2000 --budget 1 --save d50.pkl

Data: pixels / 255, centred, rotated into the principal directions of the fitting images. 50,000
training images fit the folds, the other 10,000 rank the candidates of a round when the search budget
is above 1, the 10,000 test images are only used for the numbers printed here. A round adds up to d
folds to the one block.

Error: unfold, keep the top d principal directions of the unfolded data, fold back, compare with the
original points. Reported as a share of the test pixel variance.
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
    _, s, Vt = np.linalg.svd(tr[perm[:50000]] - tr[perm[:50000]].mean(0), full_matrices=False); pcs = int((s ** 2 > 1e-9 * s[0] ** 2).sum())
    Vt = Vt[:pcs] * np.sign(Vt[:pcs][np.arange(pcs), np.abs(Vt[:pcs]).argmax(1)])[:, None]     # fixed signs: they differ between BLAS builds
    Z, Zte = (tr - mu) @ Vt.T, (te - mu) @ Vt.T
    pix_total = np.sum((te - te.mean(0)) ** 2); pix_lost = np.sum((te - mu) ** 2) - np.sum(Zte ** 2)
    return Z[perm[:50000]], Z[perm[50000:]], Zte, pix_total, pix_lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA); ap.add_argument("--flat", type=int, default=50, help="d, the dimension kept")
    ap.add_argument("--folds", type=int, default=2000, help="folds in the block"); ap.add_argument("--budget", type=float, default=1.0, help="climbs per kept fold")
    ap.add_argument("--every", type=int, default=5, help="report the error every so many rounds"); ap.add_argument("--save"); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(); d = a.flat
    Xf, Xv, Xt, pix_total, pix_lost = load(a.data); tot = np.sum((Xt - Xt.mean(0)) ** 2); t0 = time.time()
    B, N, c, sizes = FB.peel_block(Xf, Xv, a.folds, d, budget=a.budget, verbose=a.verbose); dt = time.time() - t0
    if a.save:
        pickle.dump(dict(N=N.cpu().numpy(), c=c.cpu().numpy(), sizes=sizes, flat=d, budget=a.budget, normal=B.Vt), open(a.save, "wb"))
    err = lambda k: (B.error(N[:k], c[:k], Xt) * tot + pix_lost) / pix_total; e0 = err(0)
    print(f"d = {d}; one strict block, {sum(sizes)} folds, search budget {a.budget:g}, {len(sizes)} rounds, {dt:.0f} s\nround folds  error   times below PCA\n  PCA     0  {e0:.4f}  1.00")
    for l, k in enumerate(np.cumsum(sizes)):
        if (l + 1) % a.every == 0 or l + 1 == len(sizes):
            print(f"{l + 1:5d} {k:5d}  {err(k):.4f}  {e0 / err(k):.2f}", flush=True)


if __name__ == "__main__":
    main()
