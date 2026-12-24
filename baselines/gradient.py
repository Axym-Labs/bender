#!/usr/bin/env python3
"""The same block, dense or convolutional, trained end to end with Adam: the reference for the fit by regressions.

    ./run.sh baselines/gradient.py --data mnist --block dense --numbers 50 --folds 2000 --epochs 360
    ./run.sh baselines/gradient.py --data cifar100 --block conv --numbers 4 --folds 500 --passes 3 --epochs 90

Sheet as in blocks/block.py, shifts exactly perpendicular to the directions read, folds shared between encoder and decoder. Encoders:
  back    t is read off, then `passes` times what is left goes back through the folds; a pass ends with fitted M x M matrices instead of a solved system
  stack   control without the way back: the block itself, stacked `passes` times, z <- z + relu(t N - c) V, with its own reading of t in every layer
passes = 0: t is only read off. A pass there and back costs two passes through the block, a stacked block one.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data
from blocks import Conv, Dense, dev


class Net(torch.nn.Module):
    def __init__(s, maps, X, numbers, folds, passes, encoder="back"):
        super().__init__(); s.maps, s.encoder = maps, encoder; par = lambda v: torch.nn.Parameter(v.clone()); mean = X.mean(0); x = maps.rows(maps.split(X[:50000 // maps.places] - mean)).double(); lam, U = torch.linalg.eigh(x.T @ x / len(x)); M, C, w = numbers, maps.channels, maps.window; U, sd = U[:, -M:].float(), lam[-M:].sqrt().float(); s.register_buffer("mean", mean)
        s.Q, s.A, s.read, s.b = par(U), par(torch.diag(sd)), par(U / sd), par(torch.zeros(C, device=dev)); s.L, s.V = par(torch.zeros(w, M, C, device=dev)), par(torch.zeros(w, folds, C, device=dev)); s.N, s.c = par(torch.randn(w, M, folds, device=dev) / (3 * M * w) ** 0.5), par(torch.randn(folds, device=dev) / 3 ** 0.5)
        many = lambda v: torch.nn.ParameterList([par(v) for _ in range(passes)])
        if encoder == "back":
            s.K, s.R = many(torch.diag(0.5 / sd ** 2)), many(torch.zeros(M, M, device=dev))
        else:
            s.K, s.R = many(U / sd), many(torch.full((1,), -0.5, device=dev))

    def forward(s, x):
        m = s.maps; Q = torch.linalg.qr(s.Q)[0]; out = lambda W: W - (W @ Q) @ Q.T; L, V, own, b, c = out(s.L), out(s.V), s.A @ Q.T, m.shape(s.b), m.shape(s.c)
        hinge = lambda t: m.apply(t, s.N) - c; decode = lambda t, h: b + m.mix(t, own) + m.apply(t, L) + m.apply(h, V)
        if s.encoder == "stack":
            z = x
            for K, R in zip(s.K, s.R):
                z = z + R * m.apply(torch.relu(hinge(m.mix(z, K))), V)
            t = m.mix(z - b, s.read)
        else:
            t = m.mix(x - b, s.read); move = torch.zeros_like(t)
            for K, R in zip(s.K, s.R):
                u = hinge(t); on = (u > 0).float(); r = x - decode(t, u * on); q = m.mix(r, own.T) + m.adjoint(r, L) + m.adjoint(m.adjoint(r, V) * on, s.N); move = m.mix(q, K) + m.mix(move, R); t = t + move
        return decode(t, torch.relu(hinge(t)))

    def error(s, X):
        x = s.maps.split(X - s.mean)
        with torch.no_grad():
            return float(sum(((a - s(a)) ** 2).double().sum() for a in x.split(1000)) / ((x - x.mean(0)) ** 2).double().sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", choices=data.SETS, default="mnist"); ap.add_argument("--block", choices=["dense", "conv"], default="dense"); ap.add_argument("--encoder", choices=["back", "stack"], default="back")
    for n, v in (("numbers", 50), ("folds", 2000), ("passes", 3), ("stride", 4), ("kernel", 3), ("epochs", 120), ("batch", 256), ("seed", 0)): ap.add_argument("--" + n, type=int, default=v)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--save"); a = ap.parse_args(); torch.manual_seed(a.seed); (Xf, Xv, Xt), shape = data.load(a.data); maps = Dense(Xf.shape[1]) if a.block == "dense" else Conv(**shape, stride=a.stride, kernel=a.kernel)
    net = Net(maps, Xf, a.numbers, a.folds, a.passes, a.encoder); opt = torch.optim.Adam(net.parameters(), lr=a.lr); each = len(Xf) // a.batch; sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * each, pct_start=0.05); x = maps.split(Xf - net.mean); t0 = time.time()
    for ep in range(1, a.epochs + 1):
        for ix in torch.randperm(len(x), device=dev)[:each * a.batch].split(a.batch):
            loss = ((x[ix] - net(x[ix])) ** 2).sum() / a.batch; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); sch.step()
        if ep % max(1, a.epochs // 3) == 0:
            print(f"{a.data}, {a.block}, {a.numbers} numbers, {a.folds} folds, {a.passes} passes ({a.encoder}), epoch {ep} of {a.epochs}: fitting {net.error(Xf[:10000]):.4f}, held out {net.error(Xv):.4f}, test {net.error(Xt):.4f} [{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB]", flush=True)
    if a.save:
        torch.save(net.state_dict(), a.save)


if __name__ == "__main__":
    main()
