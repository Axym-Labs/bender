#!/usr/bin/env python3
"""The convolutional block of conv_block.py with the same kind of encoder, trained end to end with Adam: the reference for the fit by regressions.

    ./run.sh baseline_conv_gradient.py --stride 4 --numbers 4 --folds 500 --kernel 3 --epochs 60

Same sheet (two convolutions, shifts exactly perpendicular to the directions read), same way there and back through the shared folds. As in
baseline_gradient.py, a pass ends with fitted M x M matrices instead of a solved system; 3 passes cost as much as the encoder of the block.
"""
import argparse
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as nn

dev = "cuda"


def cifar100(path="~/main/data/cifar-100/cifar-100-python/"):
    """fitting (45,000), held-out (5,000) and test images (10,000), rows of 3 x 32 x 32 pixels, relative to the mean fitting image"""
    read = lambda f: pickle.load(open(os.path.expanduser(path) + f, "rb"), encoding="latin1")["data"] / 255.0
    tr, te = read("train")[np.random.default_rng(0).permutation(50000)], read("test"); sets = [torch.as_tensor(q, device=dev, dtype=torch.float32) for q in (tr[:45000], tr[45000:], te)]; return [q - sets[0].mean(0) for q in sets]


class Net(torch.nn.Module):
    def __init__(s, X, stride, M, k, kernel, passes):
        super().__init__(); s.C, s.pad, s.passes = X.shape[1], kernel // 2, passes; par = lambda v: torch.nn.Parameter(v.clone()); y = X[:5000].permute(0, 2, 3, 1).reshape(-1, s.C); lam, U = torch.linalg.eigh(torch.cov(y.T.double())); U, sd = U[:, -M:].float(), lam[-M:].sqrt().float()
        s.Q, s.A, s.read, s.b = par(U), par(torch.diag(sd)), par(U / sd), par(torch.zeros(s.C, device=dev)); s.L = par(torch.zeros(s.C, M, kernel, kernel, device=dev)); s.V = par(torch.zeros(s.C, k, kernel, kernel, device=dev)); s.N = par(torch.randn(k, M, kernel, kernel, device=dev) / (3 * M * kernel ** 2) ** .5); s.c = par(torch.randn(k, device=dev) / 3 ** .5)
        s.K = torch.nn.ParameterList([par(torch.diag(0.5 / sd ** 2)) for _ in range(passes)]); s.R = torch.nn.ParameterList([par(torch.zeros(M, M, device=dev)) for _ in range(passes)])

    def forward(s, x):
        Q = torch.linalg.qr(s.Q)[0]; out = lambda w: w - torch.einsum("cm,dm,dkab->ckab", Q, Q, w); L, V, p = out(s.L), out(s.V), s.pad; own = (Q @ s.A.T)[:, :, None, None]
        dec = lambda t, h: s.b[:, None, None] + nn.conv2d(t, own) + nn.conv2d(t, L, padding=p) + nn.conv2d(h, V, padding=p); on1 = lambda t, K: torch.einsum("nmab,mk->nkab", t, K); t = torch.einsum("ncab,cm->nmab", x - s.b[:, None, None], s.read); mv = torch.zeros_like(t)
        for K, R in zip(s.K, s.R):
            u = nn.conv2d(t, s.N, padding=p) - s.c[:, None, None]; on = (u > 0).float(); r = x - dec(t, u * on); q = nn.conv_transpose2d(r, own) + nn.conv_transpose2d(r, L, padding=p) + nn.conv_transpose2d(nn.conv_transpose2d(r, V, padding=p) * on, s.N, padding=p); mv = on1(q, K) + on1(mv, R); t = t + mv
        return dec(t, torch.relu(nn.conv2d(t, s.N, padding=p) - s.c[:, None, None]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n, v in (("stride", 4), ("numbers", 4), ("folds", 500), ("kernel", 3), ("epochs", 60), ("passes", 3), ("batch", 128), ("seed", 0)): ap.add_argument("--" + n, type=int, default=v)
    ap.add_argument("--lr", type=float, default=1e-3); a = ap.parse_args(); torch.manual_seed(a.seed); G = 32 // a.stride; places = lambda X: X.reshape(-1, 3, G, a.stride, G, a.stride).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3 * a.stride ** 2, G, G)
    Xf, Xv, Xt = [places(q) for q in cifar100()]; net = Net(Xf, a.stride, a.numbers, a.folds, a.kernel, a.passes); opt = torch.optim.Adam(net.parameters(), lr=a.lr); steps = a.epochs * (len(Xf) // a.batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05); t0 = time.time()
    lost = lambda X: float(sum(((x - net(x)) ** 2).double().sum() for x in X.split(1000)) / (X ** 2).double().sum())
    for ep in range(1, a.epochs + 1):
        for ix in torch.randperm(len(Xf), device=dev)[:len(Xf) // a.batch * a.batch].split(a.batch):
            loss = ((Xf[ix] - net(Xf[ix])) ** 2).sum() / a.batch; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); sch.step()
        if ep % max(1, a.epochs // 3) == 0:
            with torch.no_grad(): print(f"stride {a.stride}, {a.numbers} numbers, {a.folds} folds, kernel {a.kernel}, epoch {ep} of {a.epochs}: fitting {lost(Xf[:10000]):.4f}, held out {lost(Xv):.4f}, test {lost(Xt):.4f} [{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB]", flush=True)


if __name__ == "__main__":
    main()
