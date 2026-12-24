#!/usr/bin/env python3
"""Fit one block of folds to images and compare it with PCA.

    ./run.sh run.py                                  # MNIST, dense block, 50 numbers, 2,000 folds
    ./run.sh run.py --data cifar100 --block conv     # CIFAR-100, convolutional block, 4 numbers per place (256 per image), 500 folds
    --gaussian                                       # control: Gaussian points with the covariance of the images; no folds to find

Error: encode every image as its nearest position on the folded sheet, decode it, compare. Share of the variance of the test images that is lost. PCA keeps as many
numbers per image.
"""
import argparse
import time

import torch

import blocks
import data
from baselines.pca import pca_error

DEFAULTS = dict(dense=dict(numbers=50, folds=2000), conv=dict(numbers=4, folds=500))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", choices=data.SETS, default="mnist"); ap.add_argument("--block", choices=["dense", "conv"], default="dense"); ap.add_argument("--stride", type=int, default=4); ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--numbers", type=int, help="per place; default 50 (dense) or 4 (conv)"); ap.add_argument("--folds", type=int, help="default 2,000 (dense) or 500 (conv)"); ap.add_argument("--rounds", type=int, help="search budget; default 160 (dense) or 60 (conv)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--every", type=int, default=20, help="report every so many rounds"); ap.add_argument("--gaussian", action="store_true"); ap.add_argument("--save"); a = ap.parse_args()
    sets, shape = data.load(a.data); Xf, Xv, Xt = data.gaussian(sets, a.seed) if a.gaussian else sets; how = blocks.dense(Xf.shape[1]) if a.block == "dense" else blocks.conv(**shape, stride=a.stride, kernel=a.kernel)
    numbers, folds, rounds = a.numbers or DEFAULTS[a.block]["numbers"], a.folds or DEFAULTS[a.block]["folds"], a.rounds or how["rounds"]; how["rounds"] = rounds; per = numbers * how["maps"].places; e0 = pca_error(Xf, Xt, per); spent, last = 0.0, time.time()
    print(f"{a.data}{' (Gaussian)' if a.gaussian else ''}, {a.block} block, {per} numbers per image, {folds} folds. PCA {e0:.4f}\nround  test    below PCA  held out  fitting  time without reports", flush=True)

    def report(r, B):
        nonlocal spent, last
        torch.cuda.synchronize(); spent += time.time() - last
        if r % a.every == 0 or r == rounds:
            e = B.error(Xt); print(f"{r:5d}  {e:.4f}  {e0 / e:.2f}       {B.error(Xv):.4f}    {B.error(Xf[:10000]):.4f}   {spent:.1f} s", flush=True)
        last = time.time()
    torch.cuda.reset_peak_memory_stats(); last = time.time(); B = blocks.fit_block(Xf, numbers=numbers, folds=folds, seed=a.seed, report=report, **how); memory = torch.cuda.max_memory_allocated() / 2 ** 30
    x = B.split(Xt[:5000]); g = torch.Generator(device=blocks.dev).manual_seed(0); noisy = x + 0.2 * torch.randn(x.shape, generator=g, device=blocks.dev); known = torch.rand(x.shape, generator=g, device=blocks.dev) < 0.5; lost = lambda y, w=1.0: float((((y - x) * w) ** 2).sum() / ((x * w) ** 2).sum()); decode = lambda t: torch.cat([B.decode(q)[0] for q in t.split(1000)])
    print(f"many more passes in the encoder (10 x 8): test {B.error(Xt, outer=10, inner=8):.4f}; unfolded and folded again: largest pixel error {max(float((B.fold(B.unfold(q)) - q).abs().max()) for q in x.split(1000)):.1e}; peak GPU memory {memory:.2f} GB\n"
          f"noise 0.2 added: {lost(noisy):.4f} lost, after encoding and decoding {lost(decode(B.encode(noisy, noise=0.04))):.4f}; half of the pixels missing: {lost(decode(B.encode(x * known, known=known)), ~known):.4f} of theirs lost")
    if a.save:
        torch.save(B.state(), a.save)


if __name__ == "__main__":
    main()
