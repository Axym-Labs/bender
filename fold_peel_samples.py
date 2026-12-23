#!/usr/bin/env python3
"""
Peel folds off a folded low-dimensional sheet using only point samples.

Setting: a d-dimensional flat patch in R^D (d small, D arbitrary), folded k
times in sequence by  F(p) = p + relu(n.p - c) u,  n.u = 0.  Only samples of
the folded sheet are given: no fold count, no parameterisation, no cells.

Objective: nothing about global flatness. A fold is accepted only by its own
signature: across its crease, the far side is the near side's continuation
moved by ONE shear (same u, same n) all along the crease. Undoing it makes
the pieces on both sides continue into each other.

Steps (repeated until no crease is left):
  1. Pieces. Local PCA on each sample's nearest neighbours finds samples whose
     neighbourhood is exactly d-dimensional; neighbours with equal tangents
     are joined into flat pieces; every other sample is attached to the piece
     whose flat it lies on. Pieces too small for that are recovered from d+2
     nearby unassigned samples on one d-flat. Pieces on the same flat merge.
  2. Creases. Two nearby pieces whose flats meet in a (d-1)-flat form a
     crease segment. Segments that continue each other across a crossing
     (four pieces around a common (d-2)-flat) and share one shear are chained
     into crease lines; fragments separated by an unsampled piece are joined
     when their union still has one uniquely determined shear.
  3. Signature. For a crease line with inactive pieces P_s and active pieces
     Q_s, solve the linear systems
         proj_perp(Q_s) u = b_s proj_perp(Q_s) t_Ps        (one u for all s)
         n.E_s = 0,  n.t_Ps = -1/b_s,  n.u = 0,  n.p_s = c  (one n, c)
     and require zero residual and b_s > 0. The crease fixes n only on the
     pieces next to it; the rest of n is chosen by a linear programme so that
     everything connected to the inactive side stays on the inactive side of
     n.x = c, and likewise for the active side. If none exists, reject.
     In codimension 1 the faces do not fix u, so n is taken from the crease.
  4. Undo x -> x - relu(n.x - c) u; accept only if every crease segment on
     that hyperplane disappears (the two flats coincide). Among accepted
     folds, those whose hyperplane the crease fixes completely go first.

The nearest-neighbour graph is computed once: folds are homeomorphisms, so it
stays a valid neighbourhood graph of the sheet while folds are undone.

Check (uses the truth only here): fresh samples of the true folded sheet are
passed through the recovered undo maps and must land on the recovered flat.

Usage:
    python fold_peel_samples.py --dim 100 --folds 20
    python fold_peel_samples.py --dim 10 --folds 10 --seed 3 --verbose
"""
import time
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def unit(v):
    return v / np.linalg.norm(v)


# ================================================================== data
def make_data(D, d, k, rng, eta=0.5, smin=0.3, smax=0.8):
    """Flat d-patch [-2,2]^d in R^D folded k times in sequence."""
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))

    def base(m):
        return rng.uniform(-2, 2, size=(m, d)) @ A.T

    pool = base(4000)
    folds = []
    for _ in range(k):
        n = unit(A @ unit(rng.normal(size=d)) + eta * unit(rng.normal(size=D)))
        u = rng.normal(size=D)
        u = unit(u - (u @ n) * n) * rng.uniform(smin, smax)
        c = n @ pool[rng.integers(len(pool))]
        pool = pool + np.maximum(pool @ n - c, 0)[:, None] * u
        folds.append((n, c, u))

    def sample(m):
        X = base(m)
        for n, c, u in folds:
            X = X + np.maximum(X @ n - c, 0)[:, None] * u
        return X

    return folds, sample


def knn(X, k, chunk=1000):
    N = len(X)
    idx = np.empty((N, k), dtype=np.int64)
    sq = (X ** 2).sum(1)
    for i in range(0, N, chunk):
        D2 = sq[i:i + chunk, None] - 2 * X[i:i + chunk] @ X.T + sq[None]
        D2[np.arange(D2.shape[0]), np.arange(i, i + D2.shape[0])] = np.inf
        idx[i:i + chunk] = np.argpartition(D2, k, axis=1)[:, :k]
    return idx


def piece_pairs(lab, nbr, npieces):
    """Pairs of pieces (a < b) with a sample of one among the neighbours of a
    sample of the other, or with a common neighbouring sample (which may be
    unassigned). Small pieces are often linked only in the second way."""
    from scipy.sparse import csr_matrix
    N, k = nbr.shape
    A = csr_matrix((np.ones(N * k, np.int8), (np.repeat(np.arange(N), k), nbr.ravel())), shape=(N, N))
    A = ((A + A.T) > 0).astype(np.int8)
    idx = np.nonzero(lab >= 0)[0]
    L = csr_matrix((np.ones(len(idx), np.int8), (idx, lab[idx])), shape=(N, npieces))
    R = ((A @ L + L) > 0).astype(np.int32)                # sample x piece: piece within one hop
    Pm = (R.T @ R).tocoo()
    keep = Pm.row < Pm.col
    return np.c_[Pm.row[keep], Pm.col[keep]]


# ============================================================ segmentation
def fit_flats(X, lab, npieces, d):
    order = np.argsort(lab, kind="stable")
    order = order[lab[order] >= 0]
    counts = np.bincount(lab[order], minlength=npieces)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    r = X.shape[1]
    O = np.zeros((npieces, r)); B = np.zeros((npieces, d, r)); bad = np.zeros(npieces, bool)
    for p in range(npieces):
        P = X[order[starts[p]:starts[p] + counts[p]]]
        O[p] = P.mean(0)
        _, s, Vt = np.linalg.svd(P - O[p], full_matrices=False)
        B[p] = Vt[:d]
        if len(s) < d or s[d - 1] < 1e-9 * max(s[0], 1e-300):
            bad[p] = True
    return O, B, bad


def segment(X, nbr, d, S):
    """Labels (-1 = unassigned), piece origins O and tangent bases B."""
    N, k = nbr.shape
    tol = 1e-7 * S
    P = X[nbr] - X[:, None, :]
    _, s, Vt = np.linalg.svd(P, full_matrices=False)
    if s.shape[1] <= d:                                  # data already d-dimensional
        lab = np.zeros(N, dtype=np.int64)
        O, B, _ = fit_flats(X, lab, 1, d)
        return lab, O, B
    flat = (s[:, d] < 1e-7 * s[:, 0]) & (s[:, d - 1] > 1e-3 * s[:, 0])
    Bl = Vt[:, :d, :]
    rows, cols = [], []
    for m in range(k):
        j = nbr[:, m]
        idx = np.nonzero(flat & flat[j])[0]
        Bi, Bj = Bl[idx], Bl[j[idx]]
        M = np.einsum("nad,nbd->nab", Bi, Bj)
        R = Bi - np.einsum("nab,nbd->nad", M, Bj)
        good = np.abs(R).reshape(len(idx), -1).max(1) < 1e-5
        rows.append(idx[good]); cols.append(j[idx][good])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    G = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(N, N))
    _, comp = connected_components(G, directed=False)
    comp[~flat] = -1
    sizes = np.bincount(comp[comp >= 0], minlength=comp.max() + 1 if comp.max() >= 0 else 0)
    keep = np.nonzero(sizes >= d + 3)[0]
    remap = -np.ones(len(sizes), dtype=np.int64); remap[keep] = np.arange(len(keep))
    lab = np.where(comp >= 0, remap[np.maximum(comp, 0)], -1)
    npieces = len(keep)
    O, B, _ = fit_flats(X, lab, npieces, d)

    def attach(lab):
        for _ in range(3):
            un = np.nonzero(lab < 0)[0]
            if len(un) == 0:
                break
            changed = False
            for m in range(k):
                cand = lab[nbr[un, m]]
                ok = (cand >= 0) & (lab[un] < 0)
                ii, cc = un[ok], cand[ok]
                if len(ii) == 0:
                    continue
                v = X[ii] - O[cc]
                proj = np.einsum("nd,nad->na", v, B[cc])
                res = v - np.einsum("na,nad->nd", proj, B[cc])
                good = np.linalg.norm(res, axis=1) < tol
                lab[ii[good]] = cc[good]
                changed |= good.any()
            if not changed:
                break
        return lab

    lab = attach(lab)

    # Small pieces: a neighbourhood never fits inside them, so local PCA
    # misses them. With exact data, d+2 nearby samples on one d-flat cannot
    # happen by chance, so such a group is a piece.
    from itertools import combinations
    un = np.nonzero(lab < 0)[0]
    if len(un):
        created = False
        for i in un:
            if lab[i] >= 0:
                continue
            cand = np.unique(np.r_[nbr[i], nbr[nbr[i]].ravel()])
            cand = cand[(lab[cand] < 0) & (cand != i)]
            if len(cand) < d + 1:
                continue
            V = X[cand] - X[i]
            dist = np.linalg.norm(V, axis=1)
            near = np.argsort(dist)[:6]
            for combo in combinations(near, d):
                Q, R = np.linalg.qr(V[list(combo)].T)
                if np.abs(np.diag(R)).min() < 1e-3 * dist[list(combo)].max():
                    continue
                res = V - (V @ Q) @ Q.T
                on = np.linalg.norm(res, axis=1) < tol
                if on.sum() >= d + 1:
                    lab[i] = npieces; lab[cand[on]] = npieces
                    npieces += 1; created = True
                    break
        if created:
            O, B, _ = fit_flats(X, lab, npieces, d)
            lab = attach(lab)
    # merge linked pieces that lie on the same flat
    for _ in range(3):
        # every pair of pieces on the same flat (exact data: no coincidences)
        Voff = O - np.einsum("pd,pad,pae->pe", O, B, B)     # offset part normal to the flat
        dd = np.linalg.norm(Voff[:, None, :] - Voff[None, :, :], axis=2)
        ia, ib = np.nonzero(np.triu(dd < 10 * tol, 1))
        pairs = np.c_[ia, ib]
        parent = np.arange(npieces)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        merged = False
        for p, q in pairs:
            M = B[p] @ B[q].T
            if np.abs(B[p] - M @ B[q]).max() < 1e-6:
                v = O[q] - O[p]
                if np.linalg.norm(v - (v @ B[p].T) @ B[p]) < tol:
                    parent[find(p)] = find(q); merged = True
        if not merged:
            break
        roots = np.array([find(x) for x in range(npieces)])
        uniq, new = np.unique(roots, return_inverse=True)
        lab = np.where(lab >= 0, new[np.maximum(lab, 0)], -1)
        npieces = len(uniq)
        O, B, _ = fit_flats(X, lab, npieces, d)
        lab = attach(lab)
    return lab, O, B


# ================================================================= creases
def find_creases(X, lab, O, B, nbr, d, S):
    """Crease segments between neighbouring pieces: dict (a,b) -> geometry."""
    N, k = nbr.shape
    tol = 1e-7 * S
    i = np.repeat(np.arange(N), k); j = nbr.ravel()
    a, b = lab[i], lab[j]
    ok = (a >= 0) & (b >= 0) & (a != b)
    i, j, a, b = i[ok], j[ok], a[ok], b[ok]
    sw = a > b
    i[sw], j[sw] = j[sw], i[sw].copy()
    a, b = np.minimum(a, b), np.maximum(a, b)
    codim1 = X.shape[1] == d + 1
    if len(a) == 0 and (codim1 or len(O) < 2):
        return {}
    length = np.linalg.norm(X[i] - X[j], axis=1)
    order = np.lexsort((length, b, a))
    i, j, a, b, length = i[order], j[order], a[order], b[order], length[order]
    first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])] if len(a) else np.zeros(0, bool)
    bounds = np.r_[np.nonzero(first)[0], len(a)]
    nxt = dict(zip(bounds[:-1], bounds[1:]))
    cent = np.zeros_like(O)
    np.add.at(cent, lab[lab >= 0], X[lab >= 0])
    cent /= np.maximum(np.bincount(lab[lab >= 0], minlength=len(O)), 1)[:, None]
    segs = {}
    direct = {(a[t], b[t]): t for t in np.nonzero(first)[0]}
    cand = list(direct) if codim1 else [tuple(pq) for pq in piece_pairs(lab, nbr, len(O))]
    for (p, q) in cand:
        t = direct.get((p, q))
        U, sv, Vh = np.linalg.svd(B[p] @ B[q].T)
        if d > 1 and sv[d - 2] < 1 - 1e-9:
            continue
        if sv[d - 1] > 1 - 1e-10:
            continue                                    # same tangent, different offset
        A = np.c_[B[p].T, -B[q].T]
        sol = np.linalg.lstsq(A, O[q] - O[p], rcond=None)[0]
        if np.linalg.norm(A @ sol - (O[q] - O[p])) > tol:
            continue                                    # flats do not meet
        pt = O[p] + sol[:d] @ B[p]
        if d > 1:
            E = (U[:, :d - 1].T @ B[p] + Vh[:d - 1] @ B[q]) / 2
            E = np.linalg.qr(E.T)[0].T
        else:
            E = np.zeros((0, X.shape[1]))
        tp = U[:, d - 1] @ B[p]; tp = unit(tp - (tp @ E.T) @ E)
        tq = Vh[d - 1] @ B[q]; tq = unit(tq - (tq @ E.T) @ E)
        if (cent[p] - pt) @ tp < 0:
            tp = -tp
        if (cent[q] - pt) @ tq < 0:
            tq = -tq

        if codim1:
            # in codimension 1 any two flats meet, so also require that the
            # links lie near the common flat and spread along it (pieces that
            # touch only at a corner have all their links at that corner)
            sl = slice(t, nxt[t])
            vi, vj = X[i[sl]] - pt, X[j[sl]] - pt
            di = np.linalg.norm(vi - (vi @ E.T) @ E, axis=1)
            dj = np.linalg.norm(vj - (vj @ E.T) @ E, axis=1)
            near = di + dj <= 3 * length[sl] + tol
            if not near.any():
                continue
            if d > 1:
                foot = (vi[near] @ E.T)
                if np.ptp(foot, axis=0).max() < 2 * np.median(length[sl][near]):
                    continue
        segs[(p, q)] = dict(E=E, t={p: tp, q: tq}, pt=pt)
    return segs


def chains(segs, d, S, B=None):
    """Group segments that continue each other across a crossing. Yields
    lists of oriented segments (inactive piece, active piece)."""
    adj = defaultdict(set)
    for p, q in segs:
        adj[p].add(q); adj[q].add(p)
    key = lambda x, y: (x, y) if x < y else (y, x)
    seen = set()
    out = []
    for seed in segs:
        if seed in seen:
            continue
        chain = [seed]                                   # oriented (P, Q)
        seen.add(seed)
        queue = [seed]
        okc = True
        while queue:
            P, Q = queue.pop()
            g0 = segs[key(P, Q)]
            for P2 in adj[P]:
                if P2 == Q:
                    continue
                for Q2 in adj[Q]:
                    if Q2 == P or Q2 == P2 or key(P2, Q2) not in segs:
                        continue
                    if key(P2, Q2) in seen:
                        continue
                    g1 = segs[key(P2, Q2)]
                    M = np.vstack([g0["E"], g1["E"], ((g1["pt"] - g0["pt"]) / S)[None]])
                    sv = np.linalg.svd(M, compute_uv=False)
                    if len(sv) > d and sv[d] > 1e-7:
                        continue                         # crease flats do not meet
                    if B is not None:
                        # the two segments must share one shear, where the
                        # faces decide that at all
                        if solve_fold([(P, Q), (P2, Q2)], segs, B, S) is None \
                                and solve_fold.u_determined:
                            continue
                    seen.add(key(P2, Q2))
                    chain.append((P2, Q2)); queue.append((P2, Q2))
        out.append(chain)
    return out, adj


# ================================================================ signature
def solve_fold(chain, segs, B, S):
    """One (n, c, u) for an oriented chain, or None. Returns residuals too."""
    key = lambda x, y: (x, y) if x < y else (y, x)
    r = B.shape[2]; m = len(chain)
    rowsA, rhs = [], []
    for s, (P, Q) in enumerate(chain):
        Pi = np.eye(r) - B[Q].T @ B[Q]
        tP = segs[key(P, Q)]["t"][P]
        blk = np.zeros((r, r + m - 1)); blk[:, :r] = Pi
        v = Pi @ tP
        if s == 0:
            rhs.append(v)
        else:
            blk[:, r + s - 1] = -v; rhs.append(np.zeros(r))
        rowsA.append(blk)
    A = np.vstack(rowsA); y = np.concatenate(rhs)
    solve_fold.last = None
    z, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-9)
    res_u = np.abs(A @ z - y).max()
    determined = rank == A.shape[1]
    solve_fold.u_determined = determined
    u = z[:r]; b = np.r_[1.0, z[r:]]
    p0 = segs[key(*chain[0])]["pt"]
    if not determined:
        # Low codimension: the shear is not fixed by the faces alone, but the
        # hyperplane may be fixed by the crease itself. Then take n from the
        # crease and solve u for that n.
        rowsN = []
        for s, (P, Q) in enumerate(chain):
            g = segs[key(P, Q)]
            rowsN += list(g["E"])
            if s:
                rowsN.append((g["pt"] - p0) / S)
        if rowsN:
            _, svn, Vn = np.linalg.svd(np.array(rowsN), full_matrices=True)
            nulldim = r - int(np.sum(svn > 1e-7 * max(svn[0], 1e-300)))
            if nulldim == 1:
                n0 = Vn[-1]
                a = np.array([-n0 @ segs[key(P, Q)]["t"][P] for P, Q in chain])
                if np.all(a < 0):
                    n0, a = -n0, -a
                if a.min() <= 1e-9:
                    return None
                rowsU, rhsU = [n0[None]], [np.zeros(1)]
                for s, (P, Q) in enumerate(chain):
                    Pi = np.eye(r) - B[Q].T @ B[Q]
                    rowsU.append(Pi); rhsU.append(Pi @ segs[key(P, Q)]["t"][P] / a[s])
                AU, yU = np.vstack(rowsU), np.concatenate(rhsU)
                u = np.linalg.lstsq(AU, yU, rcond=None)[0]
                res = np.abs(AU @ u - yU).max()
                if res > 1e-7 or np.linalg.norm(u) < 1e-9:
                    return None
                solve_fold.last = None
                return n0, n0 @ p0, u, res, True
    if res_u > 1e-7 or np.linalg.norm(u) < 1e-9 or b.min() <= 1e-9:
        return None

    rows, rh = [u / np.linalg.norm(u)], [0.0]
    for s, (P, Q) in enumerate(chain):
        g = segs[key(P, Q)]
        for e in g["E"]:
            rows.append(e); rh.append(0.0)
        rows.append(g["t"][P]); rh.append(-1.0 / b[s])
        if s:
            rows.append((g["pt"] - p0) / S); rh.append(0.0)
    Mn = np.array(rows); yn = np.array(rh)
    n = np.linalg.lstsq(Mn, yn, rcond=None)[0]
    res_n = np.abs(Mn @ n - yn).max()
    if res_n > 1e-7 * (1 + np.abs(yn).max()) or np.linalg.norm(n) < 1e-12:
        return None
    nn = np.linalg.norm(n)
    solve_fold.last = dict(Mn=Mn, yn=yn, p0=p0, n=n, u=u)
    return n / nn, (n @ p0) / nn, u * nn, max(res_u, res_n), determined


def same_flat(o1, B1, o2, B2, tol):
    M = B1 @ B2.T
    if np.abs(B1 - M @ B2).max() > 1e-6:
        return False
    v = o2 - o1
    return np.linalg.norm(v - (v @ B1.T) @ B1) < tol


def refine_normal(sys_, chain, segs, X, lab, npieces, S, members):
    """The crease fixes n only on the pieces next to it. Among the normals
    that satisfy the crease equations, find one whose hyperplane splits no
    piece: pieces connected without crossing the crease stay on one side.
    Linear programme with constraints added as they are violated."""
    from scipy.optimize import linprog
    key = lambda x, y: (x, y) if x < y else (y, x)
    Mn, yn, p0, n0 = sys_["Mn"], sys_["yn"], sys_["p0"], sys_["n"]
    r = len(n0)
    inchain = {key(P, Q) for P, Q in chain}
    rows = [p for (p, q) in segs if (p, q) not in inchain]
    cols = [q for (p, q) in segs if (p, q) not in inchain]
    G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(npieces, npieces))
    _, comp = connected_components(G, directed=False)
    sign = {}
    for P, Q in chain:
        for piece, sg in ((P, -1), (Q, 1)):
            if sign.setdefault(comp[piece], sg) != sg:
                refine_normal.why = 'crease does not separate the sheet'; return None
    _, sv, Vt = np.linalg.svd(Mn, full_matrices=True)
    rank = int(np.sum(sv > 1e-9 * sv[0]))
    Z = Vt[rank:].T                                      # free directions of n
    stol = 1e-6 * S
    Xc = X - p0
    n = n0.copy()
    cons = []                                            # (sigma, point index)
    psign = np.zeros(npieces)
    for _ in range(12):
        g = Xc @ n
        for p in range(npieces):                         # settle undecided components
            if comp[p] not in sign and len(members[p]):
                pass
        und = sorted({comp[p] for p in range(npieces)} - set(sign))
        for cidx in und:
            pts = np.concatenate([members[p] for p in range(npieces) if comp[p] == cidx])
            sign[cidx] = 1 if np.median(g[pts]) > 0 else -1
        psign = np.array([sign[comp[p]] for p in range(npieces)])
        new = []
        for p in range(npieces):
            gp = psign[p] * g[members[p]]
            bad = np.nonzero(gp < -stol)[0]
            if len(bad):
                worst = bad[np.argsort(gp[bad])[:6]]
                new += [(psign[p], members[p][w]) for w in worst]
        if not new:
            return n
        if Z.shape[1] == 0:
            refine_normal.why = 'the crease fixes the hyperplane, and it does not keep the sides apart'; return None
        cons += new
        sg = np.array([c[0] for c in cons]); idx = np.array([c[1] for c in cons])
        A_w = -(sg[:, None] * Xc[idx]) @ Z               # -sigma x.(n0 + Z w) <= 0
        b_w = (sg * (Xc[idx] @ n0))
        m = Z.shape[1]
        cvec = np.r_[np.zeros(m), np.ones(m)]            # minimise |w|_1
        A_ub = np.block([[A_w, np.zeros((len(cons), m))],
                         [np.eye(m), -np.eye(m)], [-np.eye(m), -np.eye(m)]])
        b_ub = np.r_[b_w, np.zeros(2 * m)]
        res = linprog(cvec, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * m + [(0, None)] * m,
                      method="highs")
        if res.status != 0:
            refine_normal.why = 'infeasible'; return None
        n = n0 + Z @ res.x[:m]
    refine_normal.why = 'no convergence'
    return None


def try_chain(chain, segs, X, lab, O, B, d, S, members, _depth=0):
    key = lambda x, y: (x, y) if x < y else (y, x)
    tol = 1e-7 * S
    sol = solve_fold(chain, segs, B, S)
    if sol is None:
        try_chain.reason = 'no common shear'; return None
    sys_ = solve_fold.last
    n, c, u, res, _ = sol
    free = 0 if sys_ is None else sys_["Mn"].shape[1] - int(np.linalg.matrix_rank(sys_["Mn"], tol=1e-9))
    npieces = len(O)
    assigned = lab >= 0
    stol = 1e-6 * S

    def sides(n, c):
        g = X @ n - c
        lo = np.full(npieces, np.inf); hi = np.full(npieces, -np.inf)
        np.minimum.at(lo, lab[assigned], g[assigned]); np.maximum.at(hi, lab[assigned], g[assigned])
        return lo, hi
    if sys_ is not None:
        # n is fixed only next to the crease: choose it so that every piece
        # connected to the inactive side stays inactive, and likewise active
        n2 = refine_normal(sys_, chain, segs, X, lab, npieces, S, members)
        if n2 is None:
            try_chain.reason = 'no hyperplane through the crease keeps each side whole (' + str(getattr(refine_normal, 'why', '')) + ')'; return None
        nn = np.linalg.norm(n2)
        n, c, u = n2 / nn, (n2 @ sys_["p0"]) / nn, sys_["u"] * nn
    lo, hi = sides(n, c)
    if np.any((lo < -stol) & (hi > stol)):
        try_chain.reason = 'hyperplane splits a piece'; return None
    side = np.where(hi > stol, 1, np.where(lo < -stol, -1, 0))
    for P, Q in chain:
        if side[P] > 0 or side[Q] < 0:
            try_chain.reason = 'chain piece on wrong side'; return None
    inchain0 = {key(P, Q) for P, Q in chain}
    extra = [(p, q) if side[q] > 0 else (q, p) for (p, q) in segs
             if (p, q) not in inchain0 and side[p] * side[q] < 0]
    if extra:
        if _depth >= 3:
            try_chain.reason = 'extension did not converge'; return None
        return try_chain(list(chain) + extra, segs, X, lab, O, B, d, S, members, _depth + 1)
    # undoing must remove every crease segment that straddles the hyperplane
    inchain = {key(P, Q) for P, Q in chain}
    newflat = {}

    def moved(q):
        if q not in newflat:
            pts = X[members[q]]
            pts = pts - np.maximum(pts @ n - c, 0)[:, None] * u
            o = pts.mean(0)
            _, _, Vt = np.linalg.svd(pts - o, full_matrices=False)
            newflat[q] = (o, Vt[:d])
        return newflat[q]
    for (p, q) in segs:
        sp, sq = side[p], side[q]
        straddle = sp * sq < 0 or (p, q) in inchain
        if not straddle:
            continue
        P, Q = (p, q) if sq > 0 or sp < 0 else (q, p)
        oq, Bq = moved(Q)
        if not same_flat(O[P], B[P], oq, Bq, 10 * tol):
            try_chain.reason = 'a crease on the hyperplane survives the undo'; return None
    try_chain.free = free
    return n, c, u, res


def solve_shear(chain, segs, B):
    """Common shear u of a chain from the faces alone. This does not depend
    on which side of each segment is called active. Returns (ok, unique)."""
    key = lambda x, y: (x, y) if x < y else (y, x)
    r = B.shape[2]; m = len(chain)
    rowsA, rhs = [], []
    for s, (P, Q) in enumerate(chain):
        Pi = np.eye(r) - B[Q].T @ B[Q]
        v = Pi @ segs[key(P, Q)]["t"][P]
        blk = np.zeros((r, r + m - 1)); blk[:, :r] = Pi
        if s == 0:
            rhs.append(v)
        else:
            blk[:, r + s - 1] = -v; rhs.append(np.zeros(r))
        rowsA.append(blk)
    A = np.vstack(rowsA); y = np.concatenate(rhs)
    z, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-9)
    ok = np.abs(A @ z - y).max() < 1e-7 and np.linalg.norm(z[:r]) > 1e-9 and (m == 1 or z[r:].min() > 1e-9)
    return ok, rank == A.shape[1]


def merge_chains(ch, segs, B, S):
    """Join chains whose union still has one common, uniquely determined
    shear (a crease line broken by a piece too small to hold samples).
    Returns groups of fragments; the caller tries both orientations of each."""
    solo = [solve_shear(c, segs, B)[0] or solve_fold(c, segs, B, S) is not None for c in ch]
    used = [False] * len(ch)
    out = []
    for a in range(len(ch)):
        if used[a]:
            continue
        used[a] = True
        group = [list(ch[a])]
        if solo[a]:
            for b in range(a + 1, len(ch)):
                if used[b] or not solo[b]:
                    continue
                ok, unique = solve_shear(sum(group, []) + list(ch[b]), segs, B)
                if ok and unique:
                    group.append(list(ch[b])); used[b] = True
                    continue
                if unique:
                    continue                             # faces decide, and say no
                # low codimension: the faces alone do not decide; use the
                # hyperplane through the crease as well
                for cand in (list(ch[b]), [(q, p) for p, q in ch[b]]):
                    sol = solve_fold(sum(group, []) + cand, segs, B, S)
                    if sol is not None and sol[4]:
                        group.append(cand); used[b] = True
                        break
        out.append(group)
    return out


def orientations(group, cap=6):
    """All relative orientations of a group's fragments (first one fixed)."""
    from itertools import product
    rest = group[1:1 + cap]
    for flips in product((False, True), repeat=len(rest)):
        chain = list(group[0])
        for frag, fl in zip(rest, flips):
            chain += [(q, p) for p, q in frag] if fl else list(frag)
        for frag in group[1 + cap:]:
            chain += list(frag)
        yield chain


# ==================================================================== peel
def peel(X, d, k_nn=None, verbose=False, max_folds=500):
    """X: samples (N, r). Returns dict with folds (peel order), final X, log."""
    X = X.copy()
    S = np.abs(X).max()
    k_nn = k_nn or max(10, 3 * d + 4)
    nbr = knn(X, k_nn)
    folds, log = [], []
    status = "ok"
    while True:
        lab, O, B = segment(X, nbr, d, S)
        segs = find_creases(X, lab, O, B, nbr, d, S)
        if not segs:
            break
        if len(folds) >= max_folds:
            status = "max_folds"; break
        order = np.argsort(lab, kind="stable"); order = order[lab[order] >= 0]
        counts = np.bincount(lab[order], minlength=len(O)); starts = np.r_[0, np.cumsum(counts)]
        members = {p: order[starts[p]:starts[p + 1]] for p in range(len(O))}
        ch, _ = chains(segs, d, S, B)
        ch = merge_chains(ch, segs, B, S)
        valid = []
        for group in ch:
            for chain in orientations(group):
                found = False
                for oriented in (chain, [(q, p) for p, q in chain]):
                    res = try_chain(oriented, segs, X, lab, O, B, d, S, members)
                    if res is not None:
                        valid.append((try_chain.free, -len(chain), res)); found = True
                if found:
                    break
        log.append(dict(pieces=len(O), segs=len(segs), chains=len(ch), valid=len(valid),
                        unassigned=int(np.sum(lab < 0))))
        if verbose:
            print(f"  step {len(folds)}: pieces {len(O)}, crease segments {len(segs)}, "
                  f"crease lines {len(ch)}, valid folds {len(valid)}, "
                  f"unassigned pts {int(np.sum(lab < 0))}", flush=True)
        if not valid:
            status = "stuck"; break
        # prefer folds whose hyperplane the crease fixes completely, then long creases
        valid.sort(key=lambda t: t[:2])
        n, c, u, _ = valid[0][2]
        X = X - np.maximum(X @ n - c, 0)[:, None] * u
        folds.append((n, c, u))
    lab, O, B = segment(X, nbr, d, S)
    return dict(folds=folds, X=X, lab=lab, O=O, B=B, log=log, status=status, S=S,
                creases_left=len(find_creases(X, lab, O, B, nbr, d, S)) if status != "ok" else 0)


def run(D, d, k, N, seed, verbose=False, n_test=5000):
    rng = np.random.default_rng(seed)
    truth, sample = make_data(D, d, k, rng)
    Xa = sample(N); mu = Xa.mean(0)
    _, sv, Vt = np.linalg.svd(Xa - mu, full_matrices=False)
    r = int(np.sum(sv > 1e-9 * sv[0]))
    V = Vt[:r].T
    X = (Xa - mu) @ V
    t0 = time.time()
    out = peel(X, d, verbose=verbose)
    t = time.time() - t0
    S = out["S"]
    # final flat from the largest piece; distances of all training points
    lab = out["lab"]
    big = np.argmax(np.bincount(lab[lab >= 0])) if np.any(lab >= 0) else 0
    o, Bf = out["O"][big], out["B"][big]

    def off(Y):
        v = Y - o
        return np.linalg.norm(v - (v @ Bf.T) @ Bf, axis=1) / S
    train_off = off(out["X"])
    # held-out samples of the true surface, undone by the recovered folds
    Y = (sample(n_test) - mu) @ V
    for n, c, u in out["folds"]:
        Y = Y - np.maximum(Y @ n - c, 0)[:, None] * u
    test_off = off(Y)
    return dict(D=D, d=d, k=k, N=N, seed=seed, r=r, status=out["status"], peeled=len(out["folds"]),
                creases_left=out["creases_left"], train_max=train_off.max(),
                test_max=test_off.max(), test_bad=float(np.mean(test_off > 1e-6)),
                test_rms=float(np.sqrt(np.mean(test_off ** 2))),
                multi=int(sum(l["valid"] > 1 for l in out["log"])), time=t,
                pieces0=out["log"][0]["pieces"] if out["log"] else 1,
                unassigned0=out["log"][0]["unassigned"] if out["log"] else 0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=100, help="ambient dimension D")
    ap.add_argument("--sheet", type=int, default=2, help="sheet dimension d")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    r = run(a.dim, a.sheet, a.folds, a.samples, a.seed, verbose=a.verbose)
    print(f"D={r['D']}, sheet dimension {r['d']}, {r['k']} folds, {r['N']} samples "
          f"(data spans {r['r']} dimensions)")
    print(f"status: {r['status']}; folds peeled: {r['peeled']}; crease segments left: {r['creases_left']}")
    print(f"training samples: largest distance from the recovered flat {r['train_max']:.1e} of the data scale")
    print(f"held-out samples: largest {r['test_max']:.1e}, share farther than 1e-6: {r['test_bad']:.4f}")
    print(f"time: {r['time']:.0f} s")
