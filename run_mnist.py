#!/usr/bin/env python3
"""MNIST: forward-constructed fold layers + PCA against plain PCA.

    python run_mnist.py DATA_DIR --flat 50 --layers 40 --save mnist_d50.pkl

Data: pixels / 255, centred, projected onto the top --pcs principal components of the 60,000
training images (100 components hold 91.5 % of the pixel variance). 50,000 training images fit the
folds, the other 10,000 choose between candidates and accept or reject them, the 10,000 test images
are only used for the numbers printed here.

Error: unfold, keep the top d principal directions of the unfolded data, fold back, compare with the
original points. Reported as a share of the test variance, (a) inside the --pcs space and (b) in
pixel space, where the components beyond --pcs count as lost for every method.
"""
import argparse
import os
import pickle
import time

import numpy as np

import fold_layers as FL
import fold_slices as FS


def load(data_dir, pcs=100):
    def images(name):
        raw = open(os.path.join(data_dir, name), "rb").read()
        return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784) / 255.0
    tr, te = images("train-images.idx3-ubyte"), images("t10k-images.idx3-ubyte")
    mu = tr.mean(0); _, _, Vt = np.linalg.svd(tr - mu, full_matrices=False)
    Vt = Vt[:pcs] * np.sign(Vt[:pcs][np.arange(pcs), np.abs(Vt[:pcs]).argmax(1)])[:, None]     # fixed signs: they differ between BLAS builds
    Z, Zte = (tr - mu) @ Vt.T, (te - mu) @ Vt.T
    pix_total = np.sum((te - te.mean(0)) ** 2); pix_lost = np.sum((te - mu) ** 2) - np.sum(Zte ** 2)
    perm = np.random.default_rng(0).permutation(len(Z))
    return Z[perm[:50000]], Z[perm[50000:]], Zte, pix_total, pix_lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--pcs", type=int, default=100); ap.add_argument("--flat", type=int, default=50)
    ap.add_argument("--layers", type=int, default=40); ap.add_argument("--starts", type=int, default=32)
    ap.add_argument("--free", action="store_true", help="peel_free (n and v in any direction) instead of peel_layers"); ap.add_argument("--save")
    a = ap.parse_args(); d = a.flat
    Xf, Xv, Xt, pix_total, pix_lost = load(a.data, a.pcs); tot = np.sum((Xt - Xt.mean(0)) ** 2)
    pix = lambda e: (e * tot + pix_lost) / pix_total
    ops, info = [], []; t0 = time.time()
    peel = FL.peel_free if a.free else FL.peel_layers
    sizes = peel(Xf, Xv, a.layers, q=a.pcs - d, starts=a.starts, verbose=False, ops_out=ops, info=info)[0]; dt = time.time() - t0
    if a.save:
        pickle.dump(dict(ops=ops, sizes=sizes, flat=d, pcs=a.pcs), open(a.save, "wb"))
    e0 = FS.reconstruction_error(Xf, Xt, Xt, [], d); A, B, k = Xf.copy(), Xt.copy(), 0
    print(f"flat dimension {d}; {len(sizes)} rounds, {sum(sizes)} folds, {dt:.0f} s\nround folds  error (PC space)  times below PCA  error (pixels)")
    print(f"  PCA     0  {e0:.5f}           1.00             {pix(e0):.4f}")
    for l, m in enumerate(sizes):
        N, c, U = [np.array([o[i] for o in ops[k:k + 2 * m]]) for i in range(3)]; k += 2 * m
        for Q in (A, B):
            Q -= np.maximum(Q @ N.T - c, 0) @ U
        e = FS.reconstruction_error(A, B, Xt, ops[:k], d); print(f"{l + 1:5d} {k // 2:5d}  {e:.5f}           {e0 / e:.2f}             {pix(e):.4f}", flush=True)
    if not a.free and ops:
        one = FL.one_block(Xf, ops, d); N, c, U = [np.array([o[i] for o in one]) for i in range(3)]
        A, B = [Q - np.maximum(Q @ N.T - c, 0) @ U for Q in (Xf, Xt)]; e = FS.reconstruction_error(A, B, Xt, one, d)
        print(f"strict one block (one n/v split, shifts refitted): {e:.5f}, {e0 / e:.2f} times below PCA, pixels {pix(e):.4f}")


if __name__ == "__main__":
    main()
