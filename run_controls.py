#!/usr/bin/env python3
"""Controls with known truth for the fold layers. Every change to the method should pass these before
MNIST is run again.

    python run_controls.py folded     # sheets with known folds: are they found, does the error reach the oracle?
    python run_controls.py foldfree   # data without folds: nothing may be accepted (last line is a known failure)
    python run_controls.py overhang   # sheets pushed back over themselves: peel_layers against peel_free
    --quick runs the first line of each only.
"""
import argparse
import time

import numpy as np

import fold_layers as FL
import fold_slices as FS
import sheet_controls as SC


def folded(quick):
    """error by round, against PCA and against undoing the true folds"""
    spectrum = 5.0 * np.arange(1, 51) ** -0.75                      # decaying sheet spectrum (the recorded run used MNIST's own)
    cases = [("uniform", 50, 10, 4, {}), ("clusters", 50, 10, 4, {}), ("sparse", 50, 10, 4, {}), ("uniform", 20, 10, 4, {}),
             ("uniform", 50, 30, 5, dict(spectrum=spectrum, off_share=0.095))]
    for kind, d, k, rounds, kw in cases[:1] if quick else cases:
        folds, sample, _ = SC.problem(kind, d, k, **kw); r = np.random.default_rng(5)
        Xf, Xv, Xt = [X + 0.01 * r.standard_normal(X.shape) for X in (sample(40000), sample(10000), sample(10000))]
        Yf, Yt, S = Xf.copy(), Xt.copy(), [None] * k
        for j in range(k - 1, -1, -1):
            n, c, u = folds[j]; S[j] = Yt @ n - c
            for Q in (Yf, Yt):
                Q -= np.maximum(Q @ n - c, 0)[:, None] * u
        ops = []; t0 = time.time(); sizes = FL.peel_layers(Xf, Xv, rounds, q=100 - d, verbose=False, ops_out=ops)[0]; dt = time.time() - t0
        Q, p, found = Xt.copy(), 0, set()
        for m in sizes:
            N, c, U = [np.array([o[i] for o in ops[p:p + 2 * m]]) for i in range(3)]; p += 2 * m
            found |= set(np.where(np.abs(np.corrcoef((Q @ N[::2].T).T, np.array(S))[:m, m:]).max(0) > 0.95)[0]); Q -= np.maximum(Q @ N.T - c, 0) @ U
        print(f"{kind:8s} sheet, d={d}, {k} folds: found {len(found)} of {k}; error PCA {FS.reconstruction_error(Xf, Xt, Xt, [], d):.5f} -> "
              f"{np.round(SC.layered_errors(Xf, Xt, ops, sizes, d), 5)}, true folds undone {FS.reconstruction_error(Yf, Yt, Xt, folds[::-1], d):.5f} ({dt:.0f} s)", flush=True)


def foldfree(quick):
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
        sizes = FL.peel_layers(f(50000), f(10000), 2, q=50, verbose=False)[0]; print(f"{name}: folds accepted per round {sizes} (right answer: none)", flush=True)


def overhang(quick):
    for kind, back in [("uniform", 2.5)] if quick else [("uniform", 0.0), ("uniform", 1.0), ("uniform", 2.5), ("clusters", 2.5), ("sparse", 2.5)]:
        SC.overhang_run(back, FL.peel_layers, L=6, kind=kind, label="peel_layers | ")
        SC.overhang_run(back, FL.peel_free, L=2 if quick else 5, kind=kind, starts=16, label="peel_free   | ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["folded", "foldfree", "overhang"]); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    dict(folded=folded, foldfree=foldfree, overhang=overhang)[a.what](a.quick)
