#!/usr/bin/env python3
"""MNIST in pixel space: one forward-constructed block of folds against PCA.

    python run_mnist.py --flat 50 --folds 2000 --rounds 160 --save d50.pt

Data: pixels between 0 and 1. 50,000 training images fit the block, the other 10,000 are held out (reported
only), the 10,000 test images are only used for the numbers printed here.

Error: encode every image as its nearest position on the folded sheet, decode it, compare. Share of the test pixel
variance that is lost. Compared with PCA with d components.
"""
import argparse
import os
import time

import numpy as np
import torch

import fold_block as FB

DATA = os.path.expanduser("~/main/data/MNIST/raw")                 # the unzipped idx files


def load(data_dir=DATA):
    """fitting (50,000), held-out (10,000) and test images (10,000), rows of 784 pixels between 0 and 1"""
    def images(name):
        return np.frombuffer(open(os.path.join(data_dir, name), "rb").read(), np.uint8, offset=16).reshape(-1, 784) / 255.0
    tr = images("train-images-idx3-ubyte")[np.random.default_rng(0).permutation(60000)]
    return tr[:50000], tr[50000:], images("t10k-images-idx3-ubyte")


def gaussian(sets, seed):
    """Gaussian points with the covariance of the first set, as many as in every set"""
    g = torch.Generator(device=FB.dev).manual_seed(seed); lam, U = torch.linalg.eigh(torch.cov(sets[0].T)); return [torch.randn(len(Q), len(lam), generator=g, dtype=torch.float64, device=FB.dev) * lam.clamp(min=0).sqrt() @ U.T for Q in sets]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA); ap.add_argument("--flat", type=int, default=50, help="d, the dimension kept"); ap.add_argument("--folds", type=int, default=2000, help="folds in the block")
    ap.add_argument("--rounds", type=int, default=160, help="search budget"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--every", type=int, default=40, help="report every so many rounds"); ap.add_argument("--save")
    ap.add_argument("--gaussian", action="store_true", help="control: Gaussian points with the covariance of MNIST. They have no folds; what the block gains on PCA here, it gains by winding through the cloud")
    a = ap.parse_args(); sets = [FB.f64(Q) for Q in load(a.data)]; Xf, Xv, Xt = gaussian(sets, a.seed) if a.gaussian else sets
    e0 = FB.pca_error(Xf, Xt, a.flat); spent, last = 0.0, time.time(); print(f"d = {a.flat}, {a.folds} folds, {a.rounds} rounds. PCA {e0:.4f}\nround  test    below PCA  held out  fitting  time without reports", flush=True)

    def report(r, B):
        nonlocal spent, last
        torch.cuda.synchronize(); spent += time.time() - last
        if r % a.every == 0 or r == a.rounds:
            e = B.error(Xt); print(f"{r:5d}  {e:.4f}  {e0 / e:.2f}       {B.error(Xv):.4f}    {B.error(Xf):.4f}   {spent:.1f} s", flush=True)
        last = time.time()
    torch.cuda.reset_peak_memory_stats(); last = time.time(); B = FB.fit_block(Xf, a.folds, a.flat, a.rounds, a.seed, report); memory = torch.cuda.max_memory_allocated() / 2 ** 30
    x = (Xt - B.mu).float(); g = torch.Generator(device=FB.dev).manual_seed(0); noisy = x + 0.2 * torch.randn(x.shape, generator=g, device=FB.dev); known = torch.rand(x.shape, generator=g, device=FB.dev) < 0.5
    lost = lambda y, w=1.0: float((((y - x) * w) ** 2).sum() / ((x * w) ** 2).sum()); decode = lambda t: B.decode(t)[0]
    print(f"many more passes in the encoder (20 x 8): test {B.error(Xt, outer=20, inner=8):.4f}; folding the unfolded test images back: largest pixel error {float((B.fold(B.unfold(x)) - x).abs().max()):.1e}; peak GPU memory {memory:.2f} GB\n"
          f"noise 0.2 added: {lost(noisy):.4f} lost, after encoding and decoding {lost(decode(B.encode(noisy, noise=0.04))):.4f}; half of the pixels missing: {lost(decode(B.encode(x * known, known=known)), ~known):.4f} of theirs lost")
    if a.save:
        torch.save({"left": B.left} | {n: getattr(B, n).cpu() for n in ("N", "c", "b", "L", "V", "normal", "P", "H", "middle", "slope", "rest", "mu")}, a.save)


if __name__ == "__main__":
    main()
