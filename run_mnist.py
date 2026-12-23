#!/usr/bin/env python3
"""MNIST: forward-constructed fold layers + PCA against plain PCA.

    python run_mnist.py DATA_DIR --flat 50 --method block --rounds 300 --starts 50 --every 20 --save d50.pkl

Data: pixels / 255, centred, in pixel space (rotated into the principal directions of the fitting
images; --pcs 100 keeps the top 100 only, as before 2026-12-23). 50,000 training images fit the
folds, the other 10,000 choose between candidates and accept or reject them, the 10,000 test images
are only used for the numbers printed here. A round is one pass of search, joint fit and re-test;
all rounds together build the one block.

Error: unfold, keep the top d principal directions of the unfolded data, fold back, compare with the
original points. Reported as a share of the test variance, (a) inside the input space and (b) in
pixel space, where components outside the input count as lost for every method (the same in pixel space).
"""
import argparse
import os
import pickle
import time

import numpy as np

import fold_layers as FL
import fold_slices as FS


def load(data_dir, pcs=None):
    """pcs=None: pixel space, as coordinates in all principal directions of the 50,000 fitting images that
    have variance (709 of 784; the rotation loses nothing on them). pcs=100: the top 100 principal directions
    of all 60,000 training images only, as in the runs before 2026-12-23."""
    def images(name):
        raw = open(os.path.join(data_dir, name), "rb").read()
        return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784) / 255.0
    tr, te = images("train-images.idx3-ubyte"), images("t10k-images.idx3-ubyte")
    perm = np.random.default_rng(0).permutation(len(tr)); mu = tr.mean(0)
    if pcs is None:
        _, s, Vt = np.linalg.svd(tr[perm[:50000]] - tr[perm[:50000]].mean(0), full_matrices=False); pcs = int((s ** 2 > 1e-9 * s[0] ** 2).sum())
    else:
        _, s, Vt = np.linalg.svd(tr - mu, full_matrices=False)
    Vt = Vt[:pcs] * np.sign(Vt[:pcs][np.arange(pcs), np.abs(Vt[:pcs]).argmax(1)])[:, None]     # fixed signs: they differ between BLAS builds
    Z, Zte = (tr - mu) @ Vt.T, (te - mu) @ Vt.T
    pix_total = np.sum((te - te.mean(0)) ** 2); pix_lost = np.sum((te - mu) ** 2) - np.sum(Zte ** 2)
    return Z[perm[:50000]], Z[perm[50000:]], Zte, pix_total, pix_lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--pcs", type=int, default=None, help="top principal components as input; default: pixel space"); ap.add_argument("--flat", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=40); ap.add_argument("--starts", type=int, default=32)
    ap.add_argument("--method", choices=["layers", "block", "free"], default="layers", help="layers: peel_layers, a new split every round, then one_block; "
                    "block: fold_block.peel_block, the strict block built directly, on the GPU; free: peel_free (n and v in any direction)")
    ap.add_argument("--every", type=int, default=1, help="block: report the error every so many rounds"); ap.add_argument("--save")
    ap.add_argument("--z-min", type=float, default=8.0, help="block: held-out z a fold needs to be kept; -inf keeps every climbed start")
    ap.add_argument("--thin", choices=["white", "data"], default="white", help="block: see fold_block.peel_block"); ap.add_argument("--check", action="store_true", help="block: recompute the final error with the NumPy metric")
    ap.add_argument("--threads", type=int, default=os.cpu_count()); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(); d = a.flat
    Xf, Xv, Xt, pix_total, pix_lost = load(a.data, a.pcs); tot = np.sum((Xt - Xt.mean(0)) ** 2)
    pix = lambda e: (e * tot + pix_lost) / pix_total
    ops, info = [], []; t0 = time.time(); kw = dict(starts=a.starts, verbose=a.verbose, info=info, threads=a.threads)
    e0 = FS.reconstruction_error(Xf, Xt, Xt, [], d); head = "round folds  error (PC space)  times below PCA  error (pixels)"
    line = lambda l, k, e: print(f"{l:>5} {k:5d}  {e:.5f}           {e0 / e:.2f}             {pix(e):.4f}", flush=True)
    undo = lambda Q, o: Q - np.maximum(Q @ np.array([x[0] for x in o]).T - np.array([x[1] for x in o]), 0) @ np.array([x[2] for x in o])
    if a.method == "block":
        import fold_block as FB
        B, N, c, sizes = FB.peel_block(Xf, Xv, a.rounds, d, starts=a.starts, verbose=a.verbose, info=info, thin=a.thin, z_min=a.z_min); dt = time.time() - t0
        if a.save:
            pickle.dump(dict(N=N.cpu().numpy(), c=c.cpu().numpy(), sizes=sizes, flat=d, pcs=Xf.shape[1], info=info), open(a.save, "wb"))
        print(f"flat dimension {d}; strict block built directly, {len(sizes)} rounds, {sum(sizes)} folds, {dt:.0f} s\n{head}"); line("PCA", 0, e0)
        for l, k in enumerate(np.cumsum(sizes)):
            if (l + 1) % a.every == 0 or l + 1 == len(sizes):
                line(l + 1, k, B.error(N[:k], c[:k], Xt))
        if a.check:
            o = B.ops(N, c); print(f"the same with fold_slices.reconstruction_error: {FS.reconstruction_error(undo(Xf, o), undo(Xt, o), Xt, o, d):.5f}")
        return
    peel = FL.peel_free if a.method == "free" else FL.peel_layers
    sizes = peel(Xf, Xv, a.rounds, q=Xf.shape[1] - d, ops_out=ops, **kw)[0]; dt = time.time() - t0
    if a.save:
        pickle.dump(dict(ops=ops, sizes=sizes, flat=d, pcs=Xf.shape[1], info=info), open(a.save, "wb"))
    A, B, k = Xf.copy(), Xt.copy(), 0
    print(f"flat dimension {d}; {len(sizes)} rounds, {sum(sizes)} folds, {dt:.0f} s\n{head}"); line("PCA", 0, e0)
    for l, m in enumerate(sizes):
        A, B = undo(A, ops[k:k + 2 * m]), undo(B, ops[k:k + 2 * m]); k += 2 * m
        line(l + 1, k // 2, FS.reconstruction_error(A, B, Xt, ops[:k], d))
    if a.method == "layers" and ops:
        one = FL.one_block(Xf, ops, d); e = FS.reconstruction_error(undo(Xf, one), undo(Xt, one), Xt, one, d)
        print(f"strict one block (one n/v split, shifts refitted): {e:.5f}, {e0 / e:.2f} times below PCA, pixels {pix(e):.4f}")


if __name__ == "__main__":
    main()
