"""Unfolding layers without gradient training of the layer: every round finds many folds with the
crease statistic of fold_slices.peel_sheet, fits their shifts jointly and undoes them at once.

Within a round all normals lie in the thick directions of the current data and all shifts in the
thin ones, so n_j . u_i = 0 for every pair: the folds commute and one layer is their exact inverse.
The two subspaces are taken anew from the data in every round, so folds of different rounds need
not be orthogonal; rounds are undone in order.

Per round:
 1. start directions: eigenvectors of the thin x thick x thick third moments within cells
 2. climb the crease statistic from every start
 3. keep every candidate that passes on held-out points, one per crease; fit all shifts jointly
    (see fit); re-test each fold on held-out points with the others undone, drop the weakest
    that fails, refit, until all pass
 4. undo all of them at once (the bend of each hinge, not its straight-line part)
"""
import ctypes
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fold_slices as FS

def _load():
    """Compile kinkc.c next to this file when needed. The library name carries a hash of the source,
    so an edited kinkc.c can never be run through a stale library (that crashes the interpreter)."""
    here = os.path.dirname(os.path.abspath(__file__)); src = os.path.join(here, "kinkc.c")
    tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:10]; lib = os.path.join(here, f"libkink_{tag}.so")
    if not os.path.exists(lib):
        tmp = lib + f".{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", tmp, src, "-lm"], check=True)
        os.replace(tmp, lib)
    return ctypes.CDLL(lib)


_lib = _load()
_f = np.ctypeslib.ndpointer(np.float32, flags="C"); _d = np.ctypeslib.ndpointer(np.float64, flags="C"); _i = np.ctypeslib.ndpointer(np.int32, flags="C")
_lib.kink_eval.argtypes = [ctypes.c_int] * 4 + [_f, _f, _i, _f, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), _d, _d,
                                                ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]


def kink(T, Y, ci, K, n, c, grad=False, want_rres=False, order=2):
    """fold_slices.kink_cells in C; T: thick whitened coordinates, Y: thin ones, ci: cell of each point."""
    J, gc = ctypes.c_double(), ctypes.c_double()
    v, gn = np.zeros(Y.shape[1]), np.zeros(T.shape[1])
    rr = np.empty(len(T), np.float32) if want_rres else None
    _lib.kink_eval(len(T), T.shape[1], Y.shape[1], K, T, Y, ci, n.astype(np.float32), float(c), int(grad), int(order), ctypes.byref(J), v, gn, ctypes.byref(gc),
                   rr.ctypes.data if want_rres else None)
    if want_rres:
        return J.value, v, rr
    return (J.value, v, gn, gc.value) if grad else (J.value, v)


def climb(T, Y, ci, K, n, c, iters):
    n = FS.unit(n); step = 0.1
    J, v, gn, gc = kink(T, Y, ci, K, n, c, True)
    for _ in range(iters):
        gt = gn - (gn @ n) * n; norm = np.sqrt(gt @ gt + gc * gc)
        if norm < 1e-12:
            break
        moved = False
        while step > 1e-6:
            n2 = FS.unit(n + step * gt / norm); c2 = float(np.clip(c + step * gc / norm, -1.6, 1.6))
            J2, v2, gn2, gc2 = kink(T, Y, ci, K, n2, c2, True)
            if J2 > J:
                n, c, J, gn, gc = n2, c2, J2, gn2, gc2; step *= 1.5; moved = True
                break
            step *= 0.5
        if not moved:
            break
    return n, c, J


def creases(T, Y, A, Tt, Yt, At, sd, K, starts, seed, threads, z_min, same):
    """Steps 1 to 3a of a round: start directions, climb, keep what passes on held-out points, one per crease.
    T, Y: whitened thick and thin coordinates (Tt, Yt held out); A, At: thick coordinates in their own
    units, for the cells; sd: their standard deviations. Returns the kept candidates, best first
    (dicts with n, c in whitened thick coordinates, cells ci / ct, null mean m0 and spread s0, z), and how many passed."""
    p, q = T.shape[1], Y.shape[1]; grid = np.linspace(-1.4, 1.4, 15)

    def cells(n, sd_):
        nt = (n / sd).astype(np.float32); nt /= np.linalg.norm(nt)
        a, b = A - np.outer(A @ nt, nt), At - np.outer(At @ nt, nt)
        cent = FS.kmeans(a, K, np.random.default_rng(sd_), iters=6, sub=12000)
        return FS.nearest(a, cent).astype(np.int32), FS.nearest(b, cent).astype(np.int32)

    g0 = FS.nearest(A, FS.kmeans(A, K, np.random.default_rng(seed), iters=6, sub=12000))
    cnt = np.maximum(np.bincount(g0, minlength=K), 1)[:, None]
    dm = lambda Q: Q - (np.stack([np.bincount(g0, weights=Q[:, j], minlength=K) for j in range(Q.shape[1])], 1) / cnt)[g0].astype(np.float32)
    Tc, Yc = dm(T), dm(Y); S = np.zeros((p, p))
    for a in range(q):
        Mm = ((Tc * Yc[:, a:a + 1]).T @ Tc).astype(float) / len(T); S += Mm @ Mm
    Ev = np.linalg.eigh(S)[1][:, ::-1]

    def candidate(e):
        sd_ = seed + 31 * e
        n = Ev[:, e] if e < p else FS.unit(np.random.default_rng(sd_).normal(size=p))      # random starts once the eigenvectors are used up
        for part, iters in ((1, 100), (2, 30)):                  # cells follow the climbed normal
            ci, ct = cells(n, sd_ + part)
            c = float(grid[np.argmax([kink(T, Y, ci, K, n, x)[0] for x in grid])]) if part == 1 else \
                float(max(np.r_[c, grid], key=lambda x: kink(T, Y, ci, K, n, x)[0]))
            n, c, J = climb(T, Y, ci, K, n, c, iters)
        rg = np.random.default_rng(sd_ + 5)
        null = [kink(Tt, Yt, ct, K, FS.unit(rg.normal(size=p)), 0.0)[0] for _ in range(40)]
        m0, s0 = np.mean(null), np.std(null)
        return dict(n=n, c=c, ci=ci, ct=ct, m0=m0, s0=s0, z=(kink(Tt, Yt, ct, K, n, c)[0] - m0) / s0)
    with ThreadPoolExecutor(threads) as ex:
        cand = list(ex.map(candidate, range(starts)))
    cand = sorted([k for k in cand if k["z"] >= z_min], key=lambda k: -k["z"]); keep = []
    for k in cand:                                               # one candidate per crease
        cs = [(k["n"] @ j["n"], j["c"]) for j in keep]
        if not any(abs(w) > same and abs(k["c"] - np.sign(w) * cj) < 0.3 for w, cj in cs):
            keep.append(k)
    return keep, len(cand)


def peel_layers(X, Xtest, max_layers, q, starts=32, K=None, z_min=8.0, same=0.95, seed=0, verbose=True, others=(), ops_out=None,
                info=None, threads=2, fit="ls"):
    """info: list that receives, per layer, dict(z, n_pass, n_distinct, n_kept, seconds).
    fit: how the shifts of a layer are estimated once its creases are known.
      'ls'      least squares of the thin coordinates on all hinges and the thick coordinates;
                with n_j . u_i = 0 this is a plain regression and cannot inflate the thin variance
      'smooth'  the same with the squares s_j^2 as an extra background that is not undone
      'crease'  each shift from its own crease only (unstable with many folds)"""
    X, Xtest = X.copy(), Xtest.copy(); others = [o.copy() for o in others]
    K = K or max(20, len(Xtest) // 64); sizes = []
    for it in range(max_layers):
        t0 = time.time()
        mu, V, lam = FS.whitener(X); r = len(lam)
        if r < X.shape[1] or r <= q:
            if verbose:
                print("  thin directions already flat: stop", flush=True)
            break
        Pk, Pt = (X - mu) @ V, (Xtest - mu) @ V                      # principal coordinates
        sd = np.sqrt(lam)
        T, Tt = (Pk[:, q:] / sd[q:]).astype(np.float32), (Pt[:, q:] / sd[q:]).astype(np.float32)
        Y, Yt = (Pk[:, :q] / sd[:q]).astype(np.float32), (Pt[:, :q] / sd[:q]).astype(np.float32)
        A, At = Pk[:, q:].astype(np.float32), Pt[:, q:].astype(np.float32)      # thick coordinates in their own units, for the cells
        p = r - q

        keep, n_pass = creases(T, Y, A, Tt, Yt, At, sd[q:], K, starts, seed + 7919 * it, threads, z_min, same)
        if keep:
            hinge = lambda Q, k: np.maximum(Q @ k["n"].astype(np.float32) - k["c"], 0).astype(np.float32)
            R, Rt = np.stack([hinge(T, k) for k in keep], 1), np.stack([hinge(Tt, k) for k in keep], 1)
            E = np.stack([kink(T, Y, k["ci"], K, k["n"], k["c"], want_rres=True)[2] for k in keep], 1)
            Et = np.stack([kink(Tt, Yt, k["ct"], K, k["n"], k["c"], want_rres=True)[2] for k in keep], 1)
            G, B = (E.T @ R).astype(float), (E.T @ Y).astype(float); Gt, Bt = (Et.T @ Rt).astype(float), (Et.T @ Yt).astype(float); dt = (Et.astype(float) ** 2).sum(0)
            if fit != "crease":
                F0 = np.c_[np.ones(len(T), np.float32), T] + 0.0
                if fit == "smooth":
                    F0 = np.c_[F0, np.stack([(T @ k["n"].astype(np.float32)) ** 2 for k in keep], 1)]
                Q0 = np.linalg.qr(F0.astype(float))[0]
                R0 = R - Q0 @ (Q0.T @ R); HH, HY = R0.T @ R0, R0.T @ Y
            on = np.arange(len(keep))
            while len(on):
                if fit == "crease":
                    Vj = np.linalg.solve(G[np.ix_(on, on)] + 1e-3 * np.diag(np.diag(G)[on]), B[on])
                else:
                    Vj = np.linalg.solve(HH[np.ix_(on, on)] + 1e-6 * np.trace(HH) / len(HH) * np.eye(len(on)), HY[on])
                Gn = Gt[np.ix_(on, on)].copy(); np.fill_diagonal(Gn, 0.0)
                zj = (np.sum((Bt[on] - Gn @ Vj) ** 2, 1) / dt[on] - np.array([keep[i]["m0"] for i in on])) / np.array([keep[i]["s0"] for i in on])
                w = int(np.argmin(zj))
                if zj[w] >= z_min:
                    break
                on = np.delete(on, w)
        if not keep or not len(on):
            if verbose:
                print(f"  layer {it + 1}: no fold passes: stop  [{time.time() - t0:.0f}s]", flush=True)
            break
        two = []
        for v, i in zip(Vj, on):
            k = keep[i]; n_amb = V[:, q:] @ (k["n"] / sd[q:]); cc = k["c"] + mu @ n_amb; u = V[:, :q] @ (v * sd[:q])
            s = X @ n_amb - cc; beta = float(np.cov(np.maximum(s, 0), s)[0, 1] / s.var())
            two += [(n_amb, cc, (1 - beta) * u), (-n_amb, -cc, beta * u)]
        N_, c_, U_ = np.array([o[0] for o in two]), np.array([o[1] for o in two]), np.array([o[2] for o in two])
        for Q in [X, Xtest] + others:
            Q -= np.maximum(Q @ N_.T - c_, 0) @ U_
        if ops_out is not None:
            ops_out.extend(two)
        sizes.append(len(on))
        if info is not None:
            info.append(dict(z=zj, n_pass=n_pass, n_distinct=len(keep), n_kept=len(on), seconds=time.time() - t0))
        if verbose:
            print(f"  layer {it + 1}: {n_pass} candidates pass, {len(keep)} distinct, {len(on)} kept after the joint fit (z {zj.min():.0f} to {zj.max():.0f})  [{time.time() - t0:.0f}s]", flush=True)
    return (sizes, X, Xtest, others) if others else (sizes, X, Xtest)



def one_block(X, ops, d, ridge=1e-6):
    """Strict single block from the folds that peel_layers found in several rounds.

    The rounds of peel_layers each choose their own thick/thin split, so together they are only
    nearly one block. Here one split is used for everything: the shift subspace is the span of the
    D - d lowest-variance principal directions of X, every normal is projected into its orthogonal
    complement (n_j . v_i = 0 for all pairs, exactly), offsets are kept, and all shifts are refitted
    at once by least squares. Returns ops for fold_slices.refold / reconstruction_error; all of them
    commute, so the order does not matter."""
    mu = X.mean(0); lam, V = np.linalg.eigh(np.cov(X.T)); q = X.shape[1] - d; Vy, Vt = V[:, :q], V[:, q:]
    N = np.array([o[0] for o in ops[::2]]); c = np.array([o[1] for o in ops[::2]])
    Nt = N @ Vt; c = c - (N @ Vy) @ (Vy.T @ mu)                         # a point's thin part is replaced by its mean
    T, Y = X @ Vt, (X - mu) @ Vy
    R = np.maximum(T @ Nt.T - c, 0)
    F = np.c_[np.ones(len(X)), T]; Q = np.linalg.qr(F)[0]; R0 = R - Q @ (Q.T @ R)
    H = R0.T @ R0; A = np.linalg.solve(H + ridge * np.trace(H) / len(H) * np.eye(len(H)), R0.T @ Y)
    S = T @ Nt.T - c; sc = S - S.mean(0); beta = (sc * R).sum(0) / (sc ** 2).sum(0); out = []
    for j in range(len(c)):                                            # hinge minus its straight-line part, as two folds
        n, u = Vt @ Nt[j], Vy @ A[j]
        out += [(n, c[j], (1 - beta[j]) * u), (-n, -c[j], beta[j] * u)]
    return out


# ============================================ layers without assigned roles for n and u
#
# peel_layers looks for normals in the thick and shifts in the thin directions. A sheet that is
# pushed back over itself needs the opposite: a normal along a lift direction and a shift inside
# the sheet. Here n and u may point anywhere. What keeps the density on the sheet out of the
# evidence is a comparison: the same data with the thin coordinates shuffled against the thick
# ones. That copy has the same density on the sheet and the same spread off it, but no folds.
#
#   evidence(n, c) = gain of the hinge in all coordinates - the same gain in the shuffled copy
#   shift(n, c)    = kink vector                          - the part of it shared with the shuffled copy
#
# n . u = 0 needs no constraint for a single fold: the slice coordinate cannot bend as a function
# of itself. For a normal inside the sheet the in-sheet parts cancel exactly, which gives back
# peel_layers.
#
# A fold can be read two ways round (lift as a function of position, or position as a function of
# lift). Which reading to undo is decided by the volume it removes: the fall in log det of the
# covariance, beyond the same quantity in the shuffled copy. Undoing a fold and any linear shear
# both preserve volume, so a shear gains nothing by this measure. Candidates are ranked by the
# volume they remove per unit of shear strength (|n| |u|, shift per unit distance past the
# hyperplane; strengths below 1 count as 1): on an almost flat sheet a tiny leftover ripple can
# otherwise be 'explained' by a violent shear along the sheet.
#
# Folds share a layer only if they commute (n_j . u_i = 0 for every pair can be imposed without
# turning any shift); the others wait for the next layer.

def peel_free(X, Xtest, max_layers, q, starts=32, K=None, z_min=8.0, same=0.95, commute=0.98, seed=0, verbose=True, others=(),
              ops_out=None, info=None, threads=2):
    X, Xtest = X.copy(), Xtest.copy(); others = [o.copy() for o in others]
    K = K or max(20, len(Xtest) // 64); grid = np.linspace(-1.4, 1.4, 15); sizes = []
    for it in range(max_layers):
        t0 = time.time()
        mu, V, lam = FS.whitener(X); r = len(lam)
        if r < X.shape[1] or r <= q:
            if verbose:
                print("  thin directions already flat: stop", flush=True)
            break
        sd = np.sqrt(lam); scale = np.r_[np.full(q, sd[q]), sd[q:]]          # thin directions count as predictors by their real extent
        w = sd / scale                                                       # n . u = sum(n * w * v) for n in units of scale, v in units of sd
        rg0 = np.random.default_rng(seed + 104729 * (it + 1))

        def build(Q, pm):
            P = (Q - mu) @ V
            P2 = P.copy(); P2[:, :q] = P[pm, :q]
            f = lambda B: (np.ascontiguousarray((B / scale).astype(np.float32)), np.ascontiguousarray((B / sd).astype(np.float32)))
            return f(P), f(P2), P[:, q:].astype(np.float32)
        (T, Y), (Ts, Ys), A = build(X, rg0.permutation(len(X)))
        (Tt, Yt), (Tts, Yts), At = build(Xtest, rg0.permutation(len(Xtest)))

        def cells(n, v, sd_):
            """cells of the position in the slice: thick coordinates without the parts along n and u"""
            a, b = A, At
            dirs = [n[q:] / scale[q:]] + ([v[q:] * sd[q:]] if v is not None and np.linalg.norm(v[q:]) > 0.05 * np.linalg.norm(v) else [])
            B = np.linalg.qr(np.array(dirs).T + 1e-12)[0].astype(np.float32)
            a, b = a - (a @ B) @ B.T, b - (b @ B) @ B.T
            cent = FS.kmeans(a, K, np.random.default_rng(sd_), iters=6, sub=12000)
            return FS.nearest(a, cent).astype(np.int32), FS.nearest(b, cent).astype(np.int32)

        def ev(n, c, ci, grad=False, test=False, order=2):
            a, b, a2, b2 = (Tt, Yt, Tts, Yts) if test else (T, Y, Ts, Ys)
            f, g = kink(a, b, ci, K, n, c, grad, order=order), kink(a2, b2, ci, K, n, c, grad, order=order)
            return tuple(x - y for x, y in zip(f, g))
        one, onet = np.zeros(len(T), np.int32), np.zeros(len(Tt), np.int32)

        def shared(n, c):
            """how much of the fold's bend the shuffled copy has at the same points (both keep the same
            thick coordinates): 1 for a normal inside the sheet, 0 for one along the thin directions"""
            n = n.astype(np.float32); out = []
            for P in (T, Ts):
                s_ = P @ n; h = np.maximum(s_ - c, 0); sc = s_ - s_.mean(); out.append(h - h.mean() - sc * (sc @ h) / (sc @ sc))
            return float(np.clip((out[0] @ out[1]) / np.sqrt((out[0] @ out[0]) * (out[1] @ out[1]) + 1e-12), 0, 1))

        def volume(n, c):
            """log-volume removed by undoing the fold (held-out), beyond what the shuffled copy gives:
            with whitened coordinates and a straight-line background the explained share of the
            unexplained spread is J / N, and log det of the covariance falls by -log(1 - J / N)"""
            f = lambda a, b: -np.log(max(1 - kink(a, b, onet, 1, n, c, order=1)[0] / len(Tt), 1e-9))
            return f(Tt, Yt) - f(Tts, Yts)

        shear_of = lambda n, v: float(np.linalg.norm(n / scale) * np.linalg.norm(v * sd))

        def best_offset(n):
            """offset with the most volume removed per unit of shear, on the data"""
            best = (-1.0, 0.0)
            for x in np.linspace(-1.6, 1.6, 33):
                J, v = kink(T, Y, one, 1, n, x, order=1)
                sc_ = -np.log(max(1 - J / len(T), 1e-9)) / max(shear_of(n, v), 1.0)
                best = max(best, (sc_, float(x)))
            return best[1]

        def climb_free(n, c, ci, iters, inside=False, order=2):
            n = FS.unit(n); step = 0.1; J, v, gn, gc = ev(n, c, ci, True, order=order)
            for _ in range(iters):
                if inside:
                    gn = np.r_[np.zeros(q), gn[q:]]
                gt = gn - (gn @ n) * n; norm = np.sqrt(gt @ gt + gc * gc)
                if norm < 1e-12:
                    break
                moved = False
                while step > 1e-5:
                    n2, c2 = FS.unit(n + step * gt / norm), float(np.clip(c + step * gc / norm, -1.6, 1.6))
                    J2, v2, gn2, gc2 = ev(n2, c2, ci, True, order=order)
                    if J2 > J:
                        n, c, J, v, gn, gc = n2, c2, J2, v2, gn2, gc2; step *= 1.5; moved = True
                        break
                    step *= 0.5
                if not moved:
                    break
            return n, c, J, v

        # start directions: third moments (all x predictor x predictor) of the data minus those of the shuffled copy
        S = np.zeros((r, r)); sub = slice(None, None, max(1, len(T) // 25000))
        g0 = FS.nearest(A, FS.kmeans(A, K, np.random.default_rng(seed + 7919 * it), iters=6, sub=12000))[sub]
        cnt = np.maximum(np.bincount(g0, minlength=K), 1)[:, None]
        dm = lambda Q: Q - (np.stack([np.bincount(g0, weights=Q[:, j], minlength=K) for j in range(Q.shape[1])], 1) / cnt)[g0].astype(np.float32)
        a1, b1, a2, b2 = dm(T[sub]), dm(Y[sub]), dm(Ts[sub]), dm(Ys[sub])
        for k in range(r):
            M = ((a1 * b1[:, k:k + 1]).T @ a1 - (a2 * b2[:, k:k + 1]).T @ a2).astype(float) / len(a1); S += M @ M
        Ev = np.linalg.eigh(S)[1][:, ::-1]

        def candidate(e):
            """Two readings from every start: a crease with its normal inside the sheet, and a fold
            with a free normal, refined on the volume it removes."""
            sd_ = seed + 7919 * it + 31 * e; rg = np.random.default_rng(sd_); out = []
            start = Ev[:, e] if e < r else FS.unit(rg.normal(size=r))
            for inside in (True, False):
                n, v = start.copy(), None
                if inside:
                    if np.linalg.norm(n[q:]) < 1e-3:
                        continue
                    n = FS.unit(np.r_[np.zeros(q), n[q:]])
                for part, iters in ((1, 80), (2, 40)):
                    ci, ct = cells(n, v, sd_ + part)
                    cs = grid if part == 1 else np.r_[c, grid]
                    c = float(cs[np.argmax([ev(n, x, ci)[0] for x in cs])])
                    n, c, J, v = climb_free(n, c, ci, iters, inside)
                found_ = [(n, c, ci, ct, 2, K)]
                if not inside:
                    # Two normals from here: as found, and after climbing the volume beyond the copy.
                    # Their offsets are placed on the data alone, by the rule that ranks the folds:
                    # for a tilted normal the copy bends too, and data minus copy has no sharp peak in c.
                    cs = np.r_[c, grid]; c2 = float(cs[np.argmax([ev(n, x, one, order=1)[0] for x in cs])])
                    n2, c2, _, _ = climb_free(n, c2, one, 100, order=1)
                    found_ = [(m_, best_offset(m_), one, onet, 1, 1) for m_ in (n, n2)]
                for n, c, ci, ct, order, KK in found_:
                    rho = shared(n, c)
                    v = kink(T, Y, ci, KK, n, c, order=order)[1] - rho * kink(Ts, Ys, ci, KK, n, c, order=order)[1]
                    v = v - (v @ (n * w)) * (n * w) / ((n * w) @ (n * w))
                    nul = [ev(FS.unit(np.r_[np.zeros(q), rg.normal(size=r - q)] if inside else rg.normal(size=r)), 0.0, ct, test=True, order=order)[0] for _ in range(30)]
                    s0 = float(np.std(nul))
                    out.append(dict(n=n, c=c, v=v, rho=rho, ci=ci, ct=ct, s0=s0, order=order, z=ev(n, c, ct, test=True, order=order)[0] / s0, vol=volume(n, c), shear=shear_of(n, v)))
            return out
        with ThreadPoolExecutor(threads) as ex:
            cand = [k for ks in ex.map(candidate, range(starts)) for k in ks]
        cand = sorted([k for k in cand if k["z"] >= z_min and k["vol"] > 0], key=lambda k: -k["vol"] / max(k["shear"], 1.0)); keep, wait = [], 0
        def commuting(ks):
            """can all these folds share a layer? their shifts must survive being made perpendicular to
            all their normals (direction kept, in whitened and in original units)"""
            Nw, Vc = np.array([k["n"] for k in ks]) * w, np.array([k["v"] for k in ks])
            Vp = Vc - (Vc @ np.linalg.pinv(Nw, rcond=1e-8)) @ Nw
            cs = lambda P, Q: np.sum(P * Q, 1) / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(Q, axis=1), 1e-300)
            return min(cs(Vc, Vp).min(), cs(Vc * sd, Vp * sd).min()) > commute
        for k in cand:
            if any(abs(k["n"] @ j["n"]) > same and abs(k["c"] - np.sign(k["n"] @ j["n"]) * j["c"]) < 0.3 for j in keep):
                continue
            if len(keep) >= r // 2 or not commuting(keep + [k]):
                wait += 1; continue
            keep.append(k)
        on = np.arange(len(keep)); zj = np.zeros(0)
        if keep:
            N = np.array([k["n"] for k in keep]).astype(np.float32); c = np.array([k["c"] for k in keep], np.float32)

            def bends(P, beta=None):
                s = P @ N.T; h = np.maximum(s - c, 0)
                if beta is None:
                    sc = s - s.mean(0); beta = (sc * h).sum(0) / (sc ** 2).sum(0)
                return h - beta * s, beta
            R, beta = bends(T); Rs, bs = bends(Ts); Rt, _ = bends(Tt, beta); Rts, _ = bends(Tts, bs)

            Nall = np.array([k["n"] for k in keep]) * w; Vall = np.array([k["v"] for k in keep])
            gram = lambda Q, R_: (lambda Z_: Z_.T @ Z_)(np.c_[np.ones(len(Q)), Q, R_].astype(float))
            G1, G2 = gram(Y, R), gram(Ys, Rs)

            def shifts(on):
                """Joint least squares of the layer. Every fold's own shift direction, made perpendicular to
                all normals of the layer, spans the directions the layer moves; these are regressed on
                the bends, with all directions it does not move (the normals among them) as straight-line
                background. The same regression in the shuffled copy is subtracted, to the extent that
                a fold's bend is shared with that copy: fully for normals inside the sheet, where it
                removes exactly what the density does, not at all for normals along thin directions."""
                Nw = Nall[on]; Vc = Vall[on]; Vc = Vc - (Vc @ np.linalg.pinv(Nw)) @ Nw
                full = np.linalg.svd(Vc, full_matrices=True); m = int((full[1] > 1e-6 * full[1][0]).sum())
                QV, C = full[2][:m].T, full[2][m:].T                    # moved directions, directions left alone
                Lb = np.zeros((1 + r, 1 + r - m)); Lb[0, 0] = 1; Lb[1:, 1:] = C
                out = []
                for G_ in (G1, G2):
                    lin, rr_, lr = G_[:1 + r, :1 + r], G_[1 + r:, 1 + r:][np.ix_(on, on)], G_[:1 + r, 1 + r:][:, on]
                    BB, BR, BY = Lb.T @ lin @ Lb, Lb.T @ lr, Lb.T @ lin[:, 1:] @ QV
                    sol = np.linalg.solve(BB + 1e-9 * np.trace(BB) / len(BB) * np.eye(len(BB)), np.c_[BR, BY])
                    H, HY = rr_ - BR.T @ sol[:, :len(on)], lr[1:].T @ QV - BR.T @ sol[:, len(on):]
                    out.append(np.linalg.solve(H + 1e-6 * np.trace(H) / len(H) * np.eye(len(H)), HY))
                U = (out[0] - np.array([keep[i]["rho"] for i in on])[:, None] * out[1]) @ QV.T
                return U - (U @ np.linalg.pinv(Nw)) @ Nw
            E = [np.stack([kink(P, Q, k["ct"], K, k["n"], k["c"], want_rres=True, order=k["order"])[2] for k in keep], 1).astype(float) for P, Q in ((Tt, Yt), (Tts, Yts))]
            Gt, Bt, dt = E[0].T @ Rt, E[0].T @ Yt, (E[0] ** 2).sum(0); Js = np.sum((E[1].T @ Yts) ** 2, 1) / (E[1] ** 2).sum(0)
            while len(on):
                ix = np.ix_(on, on); U = shifts(on)
                Gn = Gt[ix].copy(); np.fill_diagonal(Gn, 0.0)
                zj = (np.sum((Bt[on] - Gn @ U) ** 2, 1) / dt[on] - Js[on]) / np.array([keep[i]["s0"] for i in on])
                b = int(np.argmin(zj))
                if zj[b] >= z_min:
                    break
                on = np.delete(on, b)
        if not len(on):
            if verbose:
                print(f"  layer {it + 1}: no fold passes: stop  [{time.time() - t0:.0f}s]", flush=True)
            break
        two = []
        for u, i in zip(U, on):
            n_amb = V @ (keep[i]["n"] / scale); ua = V @ (u * sd); cc = keep[i]["c"] + mu @ n_amb; be = float(beta[i])
            two += [(n_amb, cc, (1 - be) * ua), (-n_amb, -cc, be * ua)]
        N_, c_, U_ = [np.array([o[j] for o in two]) for j in range(3)]
        for Q in [X, Xtest] + others:
            Q -= np.maximum(Q @ N_.T - c_, 0) @ U_
        if ops_out is not None:
            ops_out.extend(two)
        sizes.append(len(on)); inside = np.linalg.norm(U[:, q:], axis=1) / np.linalg.norm(U, axis=1); tl = np.array([np.linalg.norm(keep[i]["n"][:q]) for i in on])
        if info is not None:
            info.append(dict(cand=[dict(n=V @ (k["n"] / scale), u=V @ (k["v"] * sd), vol=k["vol"], z=k["z"], order=k["order"], kept=any(k is keep[i] for i in on), listed=any(k is j for j in keep)) for k in cand],
                             u_final=np.array([V @ (x * sd) for x in U]), z=zj, vol=np.array([keep[i]["vol"] for i in on]), n_pass=len(cand), n_wait=wait, n_kept=len(on), inside=inside, tilt=tl, seconds=time.time() - t0))
        if verbose:
            print(f"  layer {it + 1}: {len(cand)} candidates pass, {len(on)} kept, {wait} do not commute and wait; z {zj.min():.0f} to {zj.max():.0f}; "
                  f"folds with a thin part in the normal > 0.3: {int((tl > 0.3).sum())}, with a shift mostly inside the sheet: {int((inside > 0.7).sum())}  [{time.time() - t0:.0f}s]", flush=True)
    return (sizes, X, Xtest, others) if others else (sizes, X, Xtest)
