#!/usr/bin/env python3
"""The network trained end to end with Adam: the reference for the fit by regressions.

    ./run.sh baselines/gradient.py --data mnist --block dense --latent 50 --folds 2000 --epochs 360
    ./run.sh baselines/gradient.py --data cifar100 --block conv --latent 4 --folds 500 --passes 3 --epochs 90
    ./run.sh baselines/gradient.py --latent 96,32 --folds 1500 --epochs 360       # two dense blocks: the sheet coordinates of the first are the input of the second

The network is a FoldNet (foldnet.py). The error of the images after its forward and its generative path is backpropagated through all blocks. A block is a Block whose sheet and encoder
are parameters (Learned): the sheet of blocks/block.py, shifts exactly perpendicular to the normal subspace, folds shared between encoder and decoder. Encoders:
  back    t is read off by a free matrix, then `passes` times what is left goes back through the folds; a pass ends with fitted M x M matrices instead of a solved system
  stack   control without the way back: the block itself, stacked `passes` times, z <- z + relu(t N - c) V, with its own reading of t in every layer
passes = 0: t is only read off. A pass there and back costs two passes through the block, a stacked block one. The images are centred by their mean image before the network.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data
from blocks import Block, Dense, dev
from foldnet import Config, FoldNet


class Learned(Block):
    """A block whose sheet and encoder are parameters (s.w). `sheet` sets the sheet of the Block from them, so that everything a Block can do holds for it; `encode` is the encoder as trained."""
    def __init__(s, maps, latent, encoder="back"):
        super().__init__(maps, latent); s.kind, s.w, s.centre = encoder, {}, torch.nn.functional.one_hot(torch.tensor(maps.window // 2), maps.window).float().to(dev)[:, None, None]

    def start(s, X, folds, passes):
        """a flat sheet with the principal directions of the inputs X (rows) as normal subspace, random creases, shifts of zero"""
        maps, M = s.maps, s.M; C, w = maps.patch_dim, maps.window; x = maps.rows(maps.split(X[:50000 // maps.locations] - X.mean(0))).double(); lam, U = torch.linalg.eigh(x.T @ x / len(x)); U, sd = U[:, -M:].float(), lam[-M:].sqrt().float(); z = lambda *n: torch.zeros(*n, device=dev)
        s.w = dict(Q=U, A=torch.diag(sd), read=U / sd, b=z(C), L=z(w, M, C), V=z(w, folds, C), N=torch.randn(w, M, folds, device=dev) / (3 * M * w) ** 0.5, c=torch.randn(folds, device=dev) / 3 ** 0.5)
        for i in range(passes):
            s.w[f"K.{i}"], s.w[f"R.{i}"] = (torch.diag(0.5 / sd ** 2), z(M, M)) if s.kind == "back" else (U / sd, torch.full((1,), -0.5, device=dev))
        return s.sheet()

    def parameters(s):
        return [v.requires_grad_() for v in s.w.values()]

    def sheet(s):
        """The sheet from the parameters. The normal subspace is the span of Q; there the image is t A alone: skip path and shifts are made exactly perpendicular to it. Called after every change of the parameters"""
        w = s.w; Q = torch.linalg.qr(w["Q"])[0]; out = lambda W: W - (W @ Q) @ Q.T; s.normal, s.read, s.first, s.b, s.N, s.c = Q, Q @ torch.linalg.inv(w["A"]), w["read"], w["b"], w["N"], w["c"]
        s.L, s.V, s.steps = out(w["L"]) + s.centre * (w["A"] @ Q.T), out(w["V"]), [(w[f"K.{i}"], w[f"R.{i}"]) for i in range(len(w) // 2 - 4)]; return s

    def encode(s, X, **how):
        m, b, out = s.maps, s.maps.shape(s.b), []
        for x in X.split(max(1, 64000 // m.locations)):
            if s.kind == "stack":
                z = x
                for K, R in s.steps:
                    z = z + R * m.apply(s.activations(m.mix(z, K))[0], s.V)
                out.append(m.mix(z - b, s.first)); continue
            t = m.mix(x - b, s.first); move = torch.zeros_like(t)
            for K, R in s.steps:
                y, on = s.decode(t); move = m.mix(s.back(x - y, on), K) + m.mix(move, R); t = t + move
            out.append(t)
        return torch.cat(out)

    def state(s):
        return {n: v.detach().clone() for n, v in s.w.items()}

    def load(s, state):
        s.w = {n: v.to(dev) for n, v in state.items() if n != "mean"}; return s.sheet()


def network(X, shape, block, latent, folds, passes=3, encoder="back", patch=4, kernel=3, kind=Learned):
    """A FoldNet to be trained, for images X (rows). latent, folds: one number per block, from the image inwards; every block starts at the principal directions of its inputs"""
    net = FoldNet(Config(**shape, block=block, patch=patch, kernel=kernel, latent=latent[-1], folds=folds[0])); assert len(latent) == 1 or block == "dense", "several blocks: dense only"; maps, x = net.maps, X
    for M, k in zip(latent, folds):
        net.blocks.append(kind(maps, M, encoder).start(x, k, passes)); maps = Dense(M)
        with torch.no_grad():
            x = net.blocks[-1].encode(net.blocks[-1].split(x))
    return net


def train(net, X, epochs, batch=256, lr=1e-3, report=None):
    """Adam on the squared error of the images X after the forward and the generative path, backpropagated through all blocks. report(epoch) is called without gradients"""
    par = [p for B in net.blocks for p in B.parameters()]; opt = torch.optim.Adam(par, lr=lr); each = len(X) // batch; sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * each, pct_start=0.05); sheets = lambda: [B.sheet() for B in net.blocks]
    for ep in range(1, epochs + 1):
        for ix in torch.randperm(len(X), device=dev)[:each * batch].split(batch):
            sheets(); loss = ((X[ix] - net.decode(net.encode(X[ix]))) ** 2).sum() / batch; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(par, 10.0); opt.step(); sch.step()
        if report:
            with torch.no_grad():
                sheets(); report(ep)
    for p in par:
        p.requires_grad_(False)
    sheets(); return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", choices=data.SETS, default="mnist"); ap.add_argument("--block", choices=["dense", "conv"], default="dense"); ap.add_argument("--encoder", choices=["back", "stack"], default="back")
    ap.add_argument("--latent", default="50"); ap.add_argument("--folds", default="2000")
    for n, v in (("passes", 3), ("patch", 4), ("kernel", 3), ("epochs", 120), ("batch", 256), ("seed", 0)): ap.add_argument("--" + n, type=int, default=v)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--save"); a = ap.parse_args(); torch.manual_seed(a.seed); (Xf, Xv, Xt), shape = data.load(a.data); mean = Xf.mean(0); W = [int(v) for v in a.latent.split(",")]; K = [int(v) for v in a.folds.split(",")]; K = K * len(W) if len(K) == 1 else K
    net = network(Xf - mean, shape, a.block, W, K, a.passes, a.encoder, a.patch, a.kernel); t0 = time.time()

    def report(ep):
        if ep % max(1, a.epochs // 3) == 0:
            print(f"{a.data}, {a.block}, {a.latent} latent, {a.folds} folds, {a.passes} passes ({a.encoder}), epoch {ep} of {a.epochs}: fitting {net.error(Xf[:10000] - mean):.4f}, held out {net.error(Xv - mean):.4f}, test {net.error(Xt - mean):.4f} [{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB]", flush=True)
    train(net, Xf - mean, a.epochs, a.batch, a.lr, report)
    if a.save:
        torch.save(dict(mean=mean, blocks=[B.state() for B in net.blocks]), a.save)


if __name__ == "__main__":
    main()
