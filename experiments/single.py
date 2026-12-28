"""Fit a network with one block to images and compare it with PCA.

    ./run.sh single                                  # MNIST, dense block, 50 sheet coordinates, 2,000 folds
    ./run.sh single --data cifar100 --block conv --density autoregressive     # CIFAR-100, convolutional block, 4 latent channels at 8 x 8 locations, 500 folds
    --gaussian                                       # control: Gaussian points with the covariance of the images; no folds to find
    --folds 1000 --passes 12 ...                     # any hyperparameter of Config in bender.py

Error: encode every image as its nearest position on the folded sheet, decode it, compare. Share of the variance of the test images that is lost. PCA keeps as many
numbers per image.
"""

import dataclasses
import time

import torch

import data
from baselines.pca import pca_error
from bender import BENDER, Config
from blocks import dev


def configure(ap):
    ap.add_argument("--data", choices=data.SETS, default="mnist")
    ap.add_argument("--gaussian", action="store_true")
    ap.add_argument("--every", type=int, default=20, help="report every so many rounds")
    ap.add_argument("--save")
    for f in dataclasses.fields(Config):
        if f.name not in ("size", "colours"):
            ap.add_argument(
                "--" + f.name, type=f.type if f.type in (int, float, str) else int
            )


def run(a, ap):
    sets, shape = data.load(a.data)
    Xf, Xv, Xt = data.gaussian(sets, a.seed or 0) if a.gaussian else sets
    own = ("data", "gaussian", "every", "save", "block")
    net = BENDER(
        Config.preset(
            a.block or "dense",
            **shape,
            **{k: v for k, v in vars(a).items() if k not in own and v is not None},
        )
    )
    c = net.config
    e0 = pca_error(Xf, Xt, net.sheet_coordinates)
    spent, last = 0.0, time.time()
    print(
        f"{a.data}{' (Gaussian)' if a.gaussian else ''}, {c.block} block, {net.sheet_coordinates} numbers per image, {c.folds} folds. PCA {e0:.4f}\nround  test    below PCA  held out  fitting  time without reports",
        flush=True,
    )

    def report(r, net):
        nonlocal spent, last
        torch.cuda.synchronize()
        spent += time.time() - last
        if r % a.every == 0 or r == c.rounds:
            e = net.error(Xt)
            print(
                f"{r:5d}  {e:.4f}  {e0 / e:.2f}       {net.error(Xv):.4f}    {net.error(Xf[:10000]):.4f}   {spent:.1f} s",
                flush=True,
            )
        last = time.time()

    torch.cuda.reset_peak_memory_stats()
    last = time.time()
    net.fit_block(Xf, report)
    memory = torch.cuda.max_memory_allocated() / 2**30
    t0 = time.time()
    net.fit_density(Xf)
    torch.cuda.synchronize()
    t0 = time.time() - t0
    if a.save:
        net.save(a.save)
    X, B = Xt[:5000], net.block
    g = torch.Generator(device=dev).manual_seed(0)
    noisy = X + 0.2 * torch.randn(X.shape, generator=g, device=dev)
    known = torch.rand(X.shape, generator=g, device=dev) < 0.5
    lost = lambda y, w=1.0: float(
        ((y - X) * w).square().sum() / ((X - X.mean(0)) * w).square().sum()
    )
    print(
        f"unfolded and folded again: largest pixel error {max(float((B.fold(B.unfold(q)) - q).abs().max()) for q in B.split(X).split(1000)):.1e}; peak GPU memory {memory:.2f} GB\n"
        f"noise 0.2 added: {lost(noisy):.4f} lost, denoised {lost(net.denoise(noisy, 0.04)):.4f}; half of the pixels missing: {lost(net.fill_in(X * known, known), ~known):.4f} of theirs lost\n"
        f"{c.density} density with {c.components} Gaussians, fitted in {t0:.0f} s: log-density per number, held out {float(net.log_density(Xv).mean()) / net.sheet_coordinates:.3f}, fitting {float(net.log_density(Xf[:10000]).mean()) / net.sheet_coordinates:.3f}"
    )
