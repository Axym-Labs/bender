"""Known-truth controls for fold_slices.peel_sheet: flat d-sheets in R^D with known folds."""
import os, pickle, time
import numpy as np
import fold_slices as FS

D = 100


def problem(kind, d, k, seed=11, spectrum=None, off_share=None, parallel=False):
    """spectrum: sds of the sheet coordinates; off_share: shifts rescaled so that the
    folds put about this share of the total variance off the sheet. parallel: all normals in the
    sheet and all shifts off it (n_j . u_i = 0 for every pair), the generative assumption of one block."""
    rng = np.random.default_rng(seed)
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))
    m9 = min(9, d)
    cen = np.zeros((10, d)); cen[:, :m9] = 2.0 * rng.normal(size=(10, m9))
    sc = np.ones(d) if spectrum is None else spectrum

    def base(m):
        if kind == "uniform":
            z = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(m, d))
        elif kind == "clusters":
            z = cen[rng.integers(10, size=m)] + rng.normal(size=(m, d))
        else:
            z = rng.exponential(size=(m, d)) - 1.0
        return (z * sc) @ A.T

    def build(scale):
        r2 = np.random.default_rng(seed + 1); pool = base(4000); folds = []
        for _ in range(k):
            n = FS.unit(A @ FS.unit(r2.normal(size=d)) + (0.0 if parallel else 0.5) * FS.unit(r2.normal(size=D)))
            u = r2.normal(size=D); u = FS.unit(u - A @ (A.T @ u) if parallel else u - (u @ n) * n) * r2.uniform(0.3, 0.8) * scale
            c = n @ pool[r2.integers(len(pool))]
            pool = pool + np.maximum(pool @ n - c, 0)[:, None] * u
            folds.append((n, c, u))
        off = pool - pool @ A @ A.T
        return folds, off.var(0).sum() / pool.var(0).sum()
    scale = 1.0
    if off_share is not None:
        for _ in range(12):
            scale *= np.sqrt(off_share / build(scale)[1])
    folds, sh = build(scale)

    def sample(m):
        X = base(m)
        for n, c, u in folds:
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X
    return folds, sample, sh


def run(name, kind, d, k, rounds, cache, noise=0.01, tag="", profile=True, N=40000, **kw):
    folds, sample, sh = problem(kind, d, k, **kw)
    nr = np.random.default_rng(5); q = D - d
    Xfit, Xval, Xte = [X + noise * nr.standard_normal(X.shape) for X in (sample(N), sample(10000), sample(10000))]
    Yf, Yt, S = Xfit.copy(), Xte.copy(), [None] * k
    for j in range(k - 1, -1, -1):
        n, c, u = folds[j]; S[j] = Yt @ n - c
        Yf -= np.maximum(Yf @ n - c, 0)[:, None] * u; Yt -= np.maximum(S[j], 0)[:, None] * u
    ops = []; t0 = time.time()
    found, Xu, _, (Xtu,) = FS.peel_sheet(Xfit, Xval, rounds, q=q, verbose=False, others=[Xte], ops_out=ops)
    Z = Xte.copy(); match = []
    for t in range(len(found)):
        s = Z @ ops[2 * t][0] - ops[2 * t][1]
        r = np.array([abs(np.corrcoef(s, Sj)[0, 1]) for Sj in S]); j = int(np.argmax(r))
        ag = np.mean((s > 0) == (S[j] > 0)); match.append((j + 1, r[j], max(ag, 1 - ag)))
        for n, c, u in ops[2 * t:2 * t + 2]:
            Z -= np.maximum(Z @ n - c, 0)[:, None] * u
    oracle = [(n, c, u) for n, c, u in reversed(folds)]
    e0 = FS.reconstruction_error(Xfit, Xte, Xte, [], d); e1 = FS.reconstruction_error(Xu, Xtu, Xte, ops, d)
    e2 = FS.reconstruction_error(Yf, Yt, Xte, oracle, d)
    ok = np.array([m[1] > 0.95 for m in match], bool)
    print(f"\n{name}: sheet dimension {d}, {k} folds, off-sheet variance share {sh:.3f}; {len(found)} rounds accepted of at most {rounds} ({time.time() - t0:.0f} s)")
    print(f"   folds matched (slice-coordinate correlation > 0.95): {len({m[0] for m in match if m[1] > 0.95})} of {k}; rounds matching none that well: {int((~ok).sum())}; "
          f"points on the right side in matched rounds: " + (f"{np.mean([m[2] for m in match if m[1] > 0.95]):.3f}" if ok.any() else "-"))
    print("   z:", np.round([f["z"] for f in found], 0)); print("   correlation:", np.round([m[1] for m in match], 2))
    print(f"   reconstruction error with {d} directions: PCA {e0:.3g} -> after unfolding {e1:.3g} (true folds undone: {e2:.3g})", flush=True)
    if profile and found:
        W = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)
        prof = FS.crease_profile(Xfit, Xte, ops, q, widths=W)
        bw = np.array([W[int(np.argmax(g))] for _, g in prof])
        print("   best rounding width per round (sd):", bw, "| matched rounds with width <= 0.2:", int((bw[ok] <= 0.2).sum()), "of", int(ok.sum()), flush=True)
    pickle.dump(dict(ops=ops, found=found, match=match, d=d, k=k, err=(e0, e1, e2)), open(os.path.join(cache, f"ctl2_{kind}_{d}_{k}{tag}.pkl"), "wb"))


# ------------------------------------------------------------------ sheets that can overhang

def overhang_problem(d, pairs, back, lift=1.0, kind="uniform", seed=21, c1=-0.5, c2=0.9):
    """Flat d-sheet in R^D; for each pair i a fold lifts the sheet along a new direction e_i,
        p -> p + lift * relu(a_i.p - c1) e_i            (a_i in the sheet)
    and a second one, whose normal is that lift direction, pushes it back,
        p -> p - back * relu(e_i.p - c2) a_i .
    In the plane (a_i, e_i) the sheet runs right, up-right, and then, once lift * back > 1, up-left:
    it overhangs itself and is no longer a function of its own directions.
    Returns folds in order, the sampler (points, sheet coordinates) and the Jacobian signs' helper."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    A, E = Q[:, :d], Q[:, d:d + pairs]
    R, _ = np.linalg.qr(rng.normal(size=(d, d)))
    a = A @ R[:, :pairs]
    folds = [(a[:, i], c1, lift * E[:, i]) for i in range(pairs)] + [(E[:, i], c2, -back * a[:, i]) for i in range(pairs)]
    m9 = min(9, d); cen = np.zeros((10, d)); cen[:, :m9] = 1.2 * rng.normal(size=(10, m9))

    def sample(m):
        if kind == "uniform":
            z = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(m, d))
        elif kind == "clusters":
            z = cen[rng.integers(10, size=m)] + 0.8 * rng.normal(size=(m, d))
        else:
            z = rng.exponential(size=(m, d)) - 1.0
        X = z @ A.T
        for n, c, u in folds:
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X
    return folds, sample, A


def overhang_share(folds, X, A, P):
    """Share of points where the sheet, projected on the plane P (D x d), runs backwards
    (sign of the projection's Jacobian differs from the majority)."""
    Y = X.copy(); act = []
    for n, c, u in reversed(folds):
        on = Y @ n > c; act.append(on); Y = Y - np.maximum(Y @ n - c, 0)[:, None] * u
    act = act[::-1]; sg = np.empty(len(X))
    for i in range(len(X)):
        J = A.copy()
        for (n, c, u), on in zip(folds, act):
            if on[i]:
                J = J + np.outer(u, n @ J)
        sg[i] = np.linalg.slogdet(P.T @ J)[0]
    return float(min(np.mean(sg > 0), np.mean(sg < 0)))


def layered_errors(Xf, Xt, ops, sizes, d):
    """reconstruction error in the original coordinates after every layer (two recorded operations per fold)"""
    A, B, k, out = Xf.copy(), Xt.copy(), 0, []
    for m in sizes:
        N_, c_, U_ = [np.array([o[i] for o in ops[k:k + 2 * m]]) for i in range(3)]; k += 2 * m
        for Q in (A, B):
            Q -= np.maximum(Q @ N_.T - c_, 0) @ U_
        out.append(FS.reconstruction_error(A, B, Xt, ops[:k], d))
    return out


def overhang_data(back, pairs=5, d=50, kind="uniform", noise=0.01, sizes=(40000, 10000, 10000), **kw):
    folds, sample, A = overhang_problem(d, pairs, back, kind=kind, **kw); nr = np.random.default_rng(5)
    clean = [sample(m) for m in sizes]
    return folds, A, clean, [X + noise * nr.standard_normal(X.shape) for X in clean]


def overhang_run(back, peel, L=8, d=50, label="", verbose=False, kind="uniform", pairs=5, noise=0.01, **kw):
    folds, A, clean, (Xf, Xv, Xt) = overhang_data(back, pairs, d, kind, noise)
    V = np.linalg.eigh(np.cov(Xf.T))[1][:, -d:]; share = overhang_share(folds, clean[2][:600], A, V)
    ops, info = [], []; t0 = time.time(); sizes = peel(Xf, Xv, L, q=D - d, verbose=verbose, ops_out=ops, info=info, **kw)[0]; dt = time.time() - t0
    Yf, Yt = Xf.copy(), Xt.copy()
    for n, c, u in reversed(folds):
        for Q in (Yf, Yt):
            Q -= np.maximum(Q @ n - c, 0)[:, None] * u
    e0 = FS.reconstruction_error(Xf, Xt, Xt, [], d); eT = FS.reconstruction_error(Yf, Yt, Xt, list(reversed(folds)), d)
    Nt = np.array([f[0] for f in folds]); un = np.array([o[0] / np.linalg.norm(o[0]) for o in ops[::2]]) if ops else np.zeros((1, D))
    cs = np.abs(un @ Nt.T); hit = cs.max(0) > 0.95
    print(f"{label}{kind}, push-back {back}: backwards over its best flat for {100 * share:.0f}% of points; folds per layer {sizes}; true folds matched {int(hit[:pairs].sum())} of {pairs} lifts, {int(hit[pairs:].sum())} of {pairs} push-backs; "
          f"error PCA {e0:.5f} -> {np.round(layered_errors(Xf, Xt, ops, sizes, d), 5)} (true folds undone {eT:.5f}) ({dt:.0f} s)", flush=True)
    return ops, sizes, info
