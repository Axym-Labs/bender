#!/usr/bin/env python3
"""Controls with known truth for the fold layers. Every change to the method should pass these before
MNIST is run again.

    python run_controls.py folded     # sheets with known folds: are they found, does the error reach the oracle?
    python run_controls.py foldfree   # data without folds: nothing may be accepted (last line is a known failure)
    python run_controls.py overhang   # sheets pushed back over themselves: peel_layers against peel_free
    --quick runs the first line of each only.
    --block tests the strict block (fold_block.peel_block, GPU) instead of peel_layers; its folded sheets are
    generated with all normals in the sheet and all shifts off it, the assumption of one block. The block
    gets four times as many folds as the sheet has; on fold-free data, where a block of a set size finds
    folds by construction, the test is that the error does not fall below PCA's.
"""
import argparse
import time

import numpy as np

import fold_layers as FL
import fold_slices as FS
import sheet_controls as SC


def folded(quick, block=False, budget=1.0):
    """error by round, against PCA and against undoing the true folds"""
    spectrum = 5.0 * np.arange(1, 51) ** -0.75                      # decaying sheet spectrum (the recorded run used MNIST's own)
    cases = [("uniform", 50, 10, 4, {}), ("clusters", 50, 10, 4, {}), ("sparse", 50, 10, 4, {}), ("uniform", 20, 10, 4, {}),
             ("uniform", 50, 30, 5, dict(spectrum=spectrum, off_share=0.095))]
    for kind, d, k, rounds, kw in cases[:1] if quick else cases:
        folds, sample, _ = SC.problem(kind, d, k, parallel=block, **kw); r = np.random.default_rng(5)
        Xf, Xv, Xt = [X + 0.01 * r.standard_normal(X.shape) for X in (sample(40000), sample(10000), sample(10000))]
        Yf, Yt, S = Xf.copy(), Xt.copy(), [None] * k
        for j in range(k - 1, -1, -1):
            n, c, u = folds[j]; S[j] = Yt @ n - c
            for Q in (Yf, Yt):
                Q -= np.maximum(Q @ n - c, 0)[:, None] * u
        t0 = time.time(); e0, e2 = FS.reconstruction_error(Xf, Xt, Xt, [], d), FS.reconstruction_error(Yf, Yt, Xt, folds[::-1], d)
        if block:
            import fold_block as FB
            B, N, c, sizes = FB.peel_block(Xf, Xv, 4 * k, d, budget=budget, verbose=False); dt = time.time() - t0; ops = B.ops(N, c)
            found = set(np.where(np.abs(np.corrcoef((Xt @ np.array([o[0] for o in ops[::2]]).T).T, np.array(S))[:len(c), len(c):]).max(0) > 0.95)[0]) if len(c) else set()
            errs = [B.error(N[:m], c[:m], Xt) for m in np.cumsum(sizes)]
        else:
            ops = []; sizes = FL.peel_layers(Xf, Xv, rounds, q=100 - d, verbose=False, ops_out=ops)[0]; dt = time.time() - t0
            Q, p, found = Xt.copy(), 0, set()
            for m in sizes:
                N, c, U = [np.array([o[i] for o in ops[p:p + 2 * m]]) for i in range(3)]; p += 2 * m
                found |= set(np.where(np.abs(np.corrcoef((Q @ N[::2].T).T, np.array(S))[:m, m:]).max(0) > 0.95)[0]); Q -= np.maximum(Q @ N.T - c, 0) @ U
            errs = SC.layered_errors(Xf, Xt, ops, sizes, d)
        print(f"{kind:8s} sheet, d={d}, {k} folds: found {len(found)} of {k} with {sum(sizes)} folds in rounds {sizes}; error PCA {e0:.5f} -> "
              f"{np.round(errs, 5)}, true folds undone {e2:.5f} ({dt:.0f} s)", flush=True)


def foldfree(quick, block=False, budget=1.0):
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
        if block:
            import fold_block as FB
            Xf, Xv, Xt = f(50000), f(10000), f(10000); B, N, c, sizes = FB.peel_block(Xf, Xv, 100, 50, budget=budget, verbose=False)
            print(f"{name}: error PCA {B.error(N[:0], c[:0], Xt):.5f} -> {B.error(N, c, Xt):.5f} with {len(c)} folds (right answer: no gain)", flush=True); continue
        sizes = FL.peel_layers(f(50000), f(10000), 2, q=50, verbose=False)[0]
        print(f"{name}: folds accepted per round {sizes} (right answer: none)", flush=True)


def overhang(quick, block=False, budget=1.0):
    for kind, back in [("uniform", 2.5)] if quick else [("uniform", 0.0), ("uniform", 1.0), ("uniform", 2.5), ("clusters", 2.5), ("sparse", 2.5)]:
        SC.overhang_run(back, FL.peel_layers, L=6, kind=kind, label="peel_layers | ")
        SC.overhang_run(back, FL.peel_free, L=2 if quick else 5, kind=kind, starts=16, label="peel_free   | ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["folded", "foldfree", "overhang"]); ap.add_argument("--quick", action="store_true"); ap.add_argument("--block", action="store_true"); ap.add_argument("--budget", type=float, default=1.0, help="block: climbs per kept fold")
    a = ap.parse_args()
    dict(folded=folded, foldfree=foldfree, overhang=overhang)[a.what](a.quick, a.block, a.budget)
