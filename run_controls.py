#!/usr/bin/env python3
"""Controls with known truth for the block. Every change to the method should pass these before MNIST is
run again.

    python run_controls.py folded      # sheets with known folds: does the error reach that of the true folds?
    python run_controls.py foldfree    # data without folds: the error must not fall below PCA's (last case is a known failure)
    --cases 0 3 runs these cases only; the cases are independent and can run side by side.

The folded sheets have all normals in the sheet and all shifts off it, the assumption of one block. In
the last four cases the folds put 0.5 to 0.75 of the variance off the sheet, so that PCA's top d
directions are far from it. The block gets 40 times as many folds as the sheet has.
"""
import argparse
import time

import numpy as np

import fold_block as FB
import sheet_controls as SC

FOLDED = [("uniform", 50, 10, {}), ("clusters", 50, 10, {}), ("sparse", 50, 10, {}), ("uniform", 20, 10, {}),
          ("uniform", 50, 30, dict(spectrum=5.0 * np.arange(1, 51) ** -0.75, off_share=0.095)),
          ("uniform", 50, 10, dict(off_share=0.3)), ("uniform", 50, 10, dict(off_share=0.6)), ("clusters", 50, 10, dict(off_share=0.6)), ("sparse", 50, 10, dict(off_share=0.6))]


def folded(i, a):
    kind, d, k, kw = FOLDED[i]; folds, sample, share, A = SC.problem(kind, d, k, **kw); r = np.random.default_rng(5)
    Xf, Xv, Xt = [X + 0.01 * r.standard_normal(X.shape) for X in (sample(40000), sample(10000), sample(10000))]
    Yf, Yt, S = Xf.copy(), Xt.copy(), []
    for n, c, u in reversed(folds):
        S.append(Yt @ n - c)
        for Q in (Yf, Yt):
            Q -= np.maximum(Q @ n - c, 0)[:, None] * u
    t0 = time.time(); B, N, c = FB.peel_block(Xf, Xv, 40 * k, d, budget=a.budget, updates=a.updates, seed=a.seed); dt = time.time() - t0; T = FB.f64(Xt)
    found = (np.abs(np.corrcoef((Xt @ B.ambient(N, c)[0].cpu().numpy().T).T, np.array(S))[:len(c), len(c):]).max(0) > 0.95).sum()
    print(f"{i} {kind}, d={d}, {k} folds, {share:.2f} of the variance off the sheet: error PCA {SC.reconstruction_error(Xf, Xt, Xt, [], d):.5f} -> block {B.error(N, c, T):.5f} "
          f"(keeping the normal coordinates {B.kept(N, c, T):.5f}), true folds undone {SC.reconstruction_error(Yf, Yt, Xt, folds[::-1], d):.5f}; "
          f"found {found} of {k}; normal subspace shares {float(((B.Vt.T @ FB.f64(A)) ** 2).sum()):.1f} of {d} dimensions with the sheet ({dt:.0f} s)", flush=True)


rng = np.random.default_rng(7); A = np.linalg.qr(np.random.default_rng(11).normal(size=(100, 50)))[0]
cen = np.zeros((10, 50)); cen[:, :9] = 2 * np.random.default_rng(12).normal(size=(10, 9))
sd = 2.0 * np.arange(1, 101) ** -0.7; mix = np.linalg.qr(np.random.default_rng(3).normal(size=(100, 100)))[0]
noise = lambda n: 0.01 * rng.standard_normal((n, 100))
FOLDFREE = [("flat uniform sheet", lambda n: rng.uniform(-1.7, 1.7, (n, 50)) @ A.T + noise(n)),
            ("flat clustered sheet", lambda n: (cen[rng.integers(10, size=n)] + rng.normal(size=(n, 50))) @ A.T + noise(n)),
            ("flat heavy-tailed sheet", lambda n: (rng.exponential(size=(n, 50)) - 1) @ A.T + noise(n)),
            ("Gaussian, decaying spectrum", lambda n: rng.standard_normal((n, 100)) * sd),
            ("KNOWN FAILURE: linear mix of heavy-tailed sources, no sheet", lambda n: ((rng.exponential(size=(n, 100)) - 1) @ mix.T) * sd)]


def foldfree(i, a):
    name, f = FOLDFREE[i]; Xf, Xv, Xt = f(50000), f(10000), f(10000); T = FB.f64(Xt)
    B, N, c = FB.peel_block(Xf, Xv, 100, 50, budget=a.budget, updates=a.updates, seed=a.seed)
    print(f"{i} {name}: error PCA {SC.reconstruction_error(Xf, Xt, Xt, [], 50):.5f} -> block {B.error(N, c, T):.5f} (keeping the normal coordinates {B.kept(N, c, T):.5f}) (right answer: no gain)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["folded", "foldfree"]); ap.add_argument("--cases", type=int, nargs="+", help="default: all"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=1, help="search budget: how often every fold is climbed again after a round"); ap.add_argument("--updates", type=int, default=1, help="re-estimations of the two subspaces per round; 0 stays at PCA's")
    a = ap.parse_args(); run, cases = (folded, FOLDED) if a.what == "folded" else (foldfree, FOLDFREE)
    for i in a.cases or range(len(cases)):
        run(i, a)
