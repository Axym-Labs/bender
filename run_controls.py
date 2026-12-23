#!/usr/bin/env python3
"""Controls with known truth for the strict block. Every change to the method should pass these before
MNIST is run again.

    python run_controls.py folded --budget 4   # sheets with known folds: are they found, does the error reach the oracle?
    python run_controls.py foldfree            # data without folds: the error must not fall below PCA's (last line is a known failure)
    --quick runs the first line of each only.

The folded sheets have all normals in the sheet and all shifts off it, the assumption of one block. The
block gets four times as many folds as the sheet has.
"""
import argparse
import time

import numpy as np

import fold_block as FB
import sheet_controls as SC


def folded(quick, budget):
    spectrum = 5.0 * np.arange(1, 51) ** -0.75                      # decaying sheet spectrum
    cases = [("uniform", 50, 10, {}), ("clusters", 50, 10, {}), ("sparse", 50, 10, {}), ("uniform", 20, 10, {}),
             ("uniform", 50, 30, dict(spectrum=spectrum, off_share=0.095))]
    for kind, d, k, kw in cases[:1] if quick else cases:
        folds, sample, _, A = SC.problem(kind, d, k, **kw); r = np.random.default_rng(5)
        Xf, Xv, Xt = [X + 0.01 * r.standard_normal(X.shape) for X in (sample(40000), sample(10000), sample(10000))]
        Yf, Yt, S = Xf.copy(), Xt.copy(), [None] * k
        for j in range(k - 1, -1, -1):
            n, c, u = folds[j]; S[j] = Yt @ n - c
            for Q in (Yf, Yt):
                Q -= np.maximum(Q @ n - c, 0)[:, None] * u
        t0 = time.time(); B, N, c, sizes = FB.peel_block(Xf, Xv, 4 * k, d, budget=budget, verbose=False); dt = time.time() - t0
        cos = np.linalg.svd(B.Vt.T @ A, compute_uv=False).min()
        found = (np.abs(np.corrcoef((Xt @ np.array([o[0] for o in B.ops(N, c)[::2]]).T).T, np.array(S))[:len(c), len(c):]).max(0) > 0.95).sum()
        print(f"{kind:8s} sheet, d={d}, {k} folds: normal subspace to sheet, smallest cosine {cos:.2f}; found {found} of {k} with {len(c)} folds in rounds {sizes}; error PCA {B.error(N[:0], c[:0], Xt):.5f} -> "
              f"{np.round([B.error(N[:m], c[:m], Xt) for m in np.cumsum(sizes)], 5)}, true folds undone {SC.reconstruction_error(Yf, Yt, Xt, folds[::-1], d):.5f} ({dt:.0f} s)", flush=True)


def foldfree(quick, budget):
    rng = np.random.default_rng(7); A = np.linalg.qr(np.random.default_rng(11).normal(size=(100, 50)))[0]
    cen = np.zeros((10, 50)); cen[:, :9] = 2 * np.random.default_rng(12).normal(size=(10, 9))
    sd = 2.0 * np.arange(1, 101) ** -0.7; mix = np.linalg.qr(np.random.default_rng(3).normal(size=(100, 100)))[0]
    noise = lambda n: 0.01 * rng.standard_normal((n, 100))
    cases = [("flat uniform sheet", lambda n: rng.uniform(-1.7, 1.7, (n, 50)) @ A.T + noise(n)),
             ("flat clustered sheet", lambda n: (cen[rng.integers(10, size=n)] + rng.normal(size=(n, 50))) @ A.T + noise(n)),
             ("flat heavy-tailed sheet", lambda n: (rng.exponential(size=(n, 50)) - 1) @ A.T + noise(n)),
             ("Gaussian, decaying spectrum", lambda n: rng.standard_normal((n, 100)) * sd),
             ("KNOWN FAILURE: linear mix of heavy-tailed sources, no sheet", lambda n: ((rng.exponential(size=(n, 100)) - 1) @ mix.T) * sd)]
    for name, f in cases[:1] if quick else cases:
        Xf, Xv, Xt = f(50000), f(10000), f(10000); B, N, c, sizes = FB.peel_block(Xf, Xv, 100, 50, budget=budget, verbose=False)
        print(f"{name}: error PCA {B.error(N[:0], c[:0], Xt):.5f} -> {B.error(N, c, Xt):.5f} with {len(c)} folds (right answer: no gain)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["folded", "foldfree"]); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget", type=float, default=1.0, help="climbs per kept fold"); a = ap.parse_args()
    dict(folded=folded, foldfree=foldfree)[a.what](a.quick, a.budget)
