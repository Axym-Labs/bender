#!/usr/bin/env python3
"""Gradient-trained reference for one block in pixel space (needs torch: uv sync --extra baselines).

    python baseline_gradient.py DATA_DIR --flat 50 --units 200 2000 16000

One strict block with PCA's split is a one-hidden-layer ReLU network from the d thick principal
coordinates to the thin ones: thin = b + sum_j v_j relu(n_j . thick - c_j). Here the same network is
trained with Adam, which is what the forward construction is compared against. --depth 3 trains a
deeper network instead: a reference for what any function of the thick coordinates could reach.
--learn-split trains the d coordinates too: x -> z = E x -> D z + sum_j w_j relu(n_j . z - c_j), started
at PCA. It contains every single block with any split, so it bounds what choosing the split can gain.

Data and splits as in run_mnist.py: 50,000 training images fit, the other 10,000 pick the epoch,
the 10,000 test images are only used for the reported error (share of the test pixel variance).
"""
import argparse
import time

import numpy as np
import torch

from run_mnist import load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--flat", type=int, nargs="+", default=[50]); ap.add_argument("--units", type=int, nargs="+", default=[200])
    ap.add_argument("--depth", type=int, default=1, help="hidden layers"); ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learn-split", action="store_true")
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xf, Xv, Xt, pix_total, pix_lost = load(a.data, None)
    mu = Xf.mean(0); lam, V = np.linalg.eigh(np.cov((Xf - mu).T)); lam, V = lam[::-1], V[:, ::-1]
    Pf, Pv, Pt = [torch.tensor((Q - mu) @ V, dtype=torch.float32, device=dev) for Q in (Xf, Xv, Xt)]
    bands = [(0, 100), (100, 200), (200, 300), (300, Xf.shape[1])]
    for d in a.flat:
        sd = torch.tensor(np.sqrt(lam[:d]), dtype=torch.float32, device=dev)
        T, Y = (lambda P: P[:, :d] / sd), (lambda P: P[:, d:])
        err = lambda R: (float((R ** 2).sum()) + pix_lost) / pix_total
        left = lambda R: ", ".join(f"{max(lo, d)}-{hi}: {float((R[:, max(lo, d) - d:hi - d] ** 2).sum()) / pix_total:.4f}" for lo, hi in bands)
        e0 = err(Y(Pt)); print(f"d={d}: PCA {e0:.4f}; by band of principal components {left(Y(Pt))}", flush=True)
        for k in a.units:
            torch.manual_seed(a.seed); t0 = time.time(); layers, w = [], d
            for _ in range(a.depth):
                layers += [torch.nn.Linear(w, k), torch.nn.ReLU()]; w = k
            net = torch.nn.Sequential(*layers, torch.nn.Linear(w, Y(Pf).shape[1])).to(dev)
            if a.learn_split:                                     # input and target: all coordinates; the linear path starts at PCA
                E = torch.nn.Linear(Pf.shape[1], d, bias=False).to(dev); Dl = torch.nn.Linear(d, Pf.shape[1], bias=False).to(dev)
                with torch.no_grad():
                    E.weight.copy_(torch.eye(d, Pf.shape[1], device=dev) / sd[:, None]); Dl.weight.copy_(torch.eye(Pf.shape[1], d, device=dev) * sd)
                net[-1] = torch.nn.Linear(w, Pf.shape[1]).to(dev); torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
                hid = net; net = lambda P, hid=hid, E=E, Dl=Dl: (lambda z: Dl(z) + hid(z))(E(P))
                T, Y = (lambda P: P), (lambda P: P); params = list(hid.parameters()) + list(E.parameters()) + list(Dl.parameters())
                left = lambda R: ", ".join(f"{lo}-{hi}: {float((R[:, lo:hi] ** 2).sum()) / pix_total:.4f}" for lo, hi in bands)
            else:
                params = list(net.parameters())
            opt = torch.optim.Adam(params, lr=a.lr); steps = a.epochs * (len(Pf) // a.batch)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
            best = (np.inf, None, 0)
            for ep in range(a.epochs):
                perm = torch.randperm(len(Pf), device=dev)
                for i in range(len(Pf) // a.batch):
                    ix = perm[i * a.batch:(i + 1) * a.batch]
                    loss = ((net(T(Pf[ix])) - Y(Pf[ix])) ** 2).sum(1).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                with torch.no_grad():
                    ev = float(((net(T(Pv)) - Y(Pv)) ** 2).sum())
                    if ev < best[0]:
                        best = (ev, Y(Pt) - net(T(Pt)), ep + 1)
            with torch.no_grad():
                tr = float(((net(T(Pf)) - Y(Pf)) ** 2).sum()) / float((Pf[:, d:] ** 2).sum()) * e0
            e = err(best[1])
            print(f"  {a.depth} hidden layer(s), {k:6d} units{', split learned' if a.learn_split else ''}: test {e:.4f} ({e0 / e:.2f} times below PCA) at epoch {best[2]} of {a.epochs}; "
                  f"final training error on the same scale {tr:.4f}; left by band {left(best[1])}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
