"""One strict block of parallel folds, built forward: found from statistics of the data, on the GPU.

All normals lie in the normal subspace (d dimensions), all shifts in the shift subspace, orthogonal to
it, so n_j . v_i = 0 for every pair and the normal coordinates never move. The block is
    shift coordinates = b + L normal coordinates + sum_j v_j relu(n_j . normal coordinates - c_j).
Both subspaces are meant to be chosen from the data. Block takes the normal subspace as an input; without
one it uses PCA's choice, the top d principal directions for the normals and the rest for the shifts.

The block has a set number of folds. A round:
 1. start directions: eigenvectors of the shift x normal x normal third moments within cells
 2. climb the crease statistic from every start; every start gives one fold
 3. with a search budget above 1, keep only the best starts / budget of the round, by the statistic on
    held-out points (more compute per fold, better folds)
 4. fit all shifts of the block, old and new, in one regression; the next round looks for creases in
    what the block leaves of the shift coordinates

crease() evaluates the statistic for many candidates in one pass. In the code T
and A are the normal coordinates (whitened, and in their own units), Y the shift coordinates.
"""
import time

import numpy as np
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
unit = lambda n: n / n.norm(dim=-1, keepdim=True)
f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
f64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)


def crease(T, Y, ci, K, n, c, grad=False, residual=False):
    """Gain of one hinge relu(s - c), s = n . T, common to all cells, in the shift coordinates Y, on top of
    1, s, s^2 fitted in every cell. T: (N, p) whitened normal coordinates, Y: (N, q) whitened shift coordinates,
    ci: (N, B) cell of every point for each of the B candidates, n: (B, p), c: (B,).
    Returns J (B,), or with grad (J, dJ/dn, dJ/dc), or with residual (J, hinge minus its background (N, B))."""
    B = ci.shape[1]
    if grad:
        n, c = n.detach().requires_grad_(), c.detach().requires_grad_()
    idx = ci + K * torch.arange(B, device=ci.device); flat = idx.reshape(-1)
    csum = lambda x: torch.zeros(K * B, dtype=x.dtype, device=x.device).scatter_add(0, flat, x.reshape(-1))
    ratio = lambda a, b: torch.where(b > 1e-9, a / b.clamp(min=1e-9), torch.zeros_like(a))
    s = T @ n.T; cnt = csum(torch.ones_like(s)).clamp(min=1)
    t = s - (csum(s) / cnt)[idx]; e1 = csum(t * t)                                  # orthogonal polynomials per cell: 1, t, t^2 - a t - b
    t2 = t * t - ratio(csum(t ** 3), e1)[idx] * t - (e1 / cnt)[idx]; e2 = csum(t2 * t2)
    r = torch.relu(s - c)
    rr = r - (csum(r) / cnt)[idx] - ratio(csum(r * t), e1)[idx] * t - ratio(csum(r * t2), e2)[idx] * t2
    den = (rr * rr).sum(0); J = ((Y.T @ rr) ** 2).sum(0) / den.clamp(min=1e-30)
    J = torch.where(den < 1e-4 * len(T), torch.zeros_like(J), J)                  # hinge indistinguishable from the background: no evidence
    if grad:
        J.sum().backward()
        return J.detach(), n.grad, c.grad
    return (J, rr) if residual else J


def climb(T, Y, ci, K, n, c, iters):
    """Local ascent of the statistic on the unit sphere of n and in c, each candidate with its own step:
    a step that gains is taken and the step grows, one that does not is halved."""
    n = unit(n); B = len(n); step = torch.full((B,), 0.1, device=dev); moves = torch.zeros(B, device=dev)
    J, gn, gc = crease(T, Y, ci, K, n, c, True)
    for _ in range(3 * iters):
        gt = gn - (gn * n).sum(1, keepdim=True) * n; norm = torch.sqrt((gt * gt).sum(1) + gc * gc)
        live = (norm > 1e-12) & (step > 1e-6) & (moves < iters)
        if not live.any():
            break
        w = (step / norm.clamp(min=1e-12))
        n2, c2 = unit(n + w[:, None] * gt), (c + w * gc).clamp(-1.6, 1.6)
        J2, gn2, gc2 = crease(T, Y, ci, K, n2, c2, True)
        ok = live & (J2 > J); o = ok[:, None]
        n, gn = torch.where(o, n2, n), torch.where(o, gn2, gn)
        c, gc, J = torch.where(ok, c2, c), torch.where(ok, gc2, gc), torch.where(ok, J2, J)
        step = torch.where(ok, step * 1.5, torch.where(live, step * 0.5, step)); moves += ok
    return n, c, J


def cells(A, At, m, K, g, sub=12000, iters=6, chunk=32):
    """Cells of the position inside the slice: k-means of the normal coordinates A without their part along
    the unit direction m, for each of the B rows of m. Returns the cells of A (N, B) and of At (Nt, B)."""
    As = A[torch.randperm(len(A), generator=g, device=dev)[:sub]]; p = A.shape[1]; out = [], []
    for b0 in range(0, len(m), chunk):
        mm = m[b0:b0 + chunk][:, None, :]; cb = mm.shape[0]; off = K * torch.arange(cb, device=dev)
        proj = lambda C: C - (C * mm).sum(-1, keepdim=True) * mm
        near = lambda P, C: ((C * C).sum(-1) - 2 * (P @ C.reshape(-1, p).T).reshape(len(P), cb, K)).argmin(-1)    # centres have no part along m
        C = proj(As[torch.rand(cb, len(As), generator=g, device=dev).argsort(1)[:, :K]])
        for _ in range(iters):
            flat = (near(As, C) + off).reshape(-1)
            cnt = torch.zeros(cb * K, device=dev).scatter_add(0, flat, torch.ones(len(flat), device=dev))
            mean = torch.zeros(cb * K, p, device=dev).index_add(0, flat, As.repeat_interleave(cb, 0)) / cnt.clamp(min=1)[:, None]
            C = torch.where((cnt > 0).reshape(cb, K, 1), proj(mean.reshape(cb, K, p)), C)
        out[0].append(near(A, C)); out[1].append(near(At, C))
    return torch.cat(out[0], 1), torch.cat(out[1], 1)


def start_directions(T, Y, A, K, g, chunk=64):
    """Eigenvectors (columns, strongest first) of the sum over shift directions a of M_a^2,
    M_a = E[T T^T Y_a] with T and Y centred within cells of the normal coordinates."""
    p = T.shape[1]; g0 = cells(A, A[:1], torch.zeros(1, p, device=dev), K, g)[0][:, 0]
    cnt = torch.zeros(K, device=dev).scatter_add(0, g0, torch.ones(len(g0), device=dev)).clamp(min=1)[:, None]
    dm = lambda Q: Q - (torch.zeros(K, Q.shape[1], device=dev).index_add(0, g0, Q) / cnt)[g0]
    Tc, Yc = dm(T), dm(Y); S = torch.zeros(p, p, dtype=torch.float64, device=dev)
    for a in range(0, Y.shape[1], chunk):
        Ya = Yc[:, a:a + chunk]; M = (Tc.T @ (Ya[:, :, None] * Tc[:, None, :]).reshape(len(T), -1)).reshape(p, Ya.shape[1], p).permute(1, 0, 2).double() / len(T)
        S += (M @ M).sum(0)
    return torch.linalg.eigh(S)[1].flip(1).float()


def creases(T, Y, A, Tt, Yt, At, sd, K, starts, keep, seed, same, batch=512):
    """Steps 1 to 3 of a round: one fold per start, at most `keep` of them, best first by z on the held-out
    points (Tt, Yt, At), one per crease. Returns normals (k, p) and offsets (k,) in the whitened normal
    coordinates, and z."""
    g = torch.Generator(device=dev).manual_seed(seed); p = T.shape[1]; grid = torch.linspace(-1.4, 1.4, 15, device=dev)
    Ev = start_directions(T, Y, A, K, g)
    n0 = torch.cat([Ev[:, :min(starts, p)].T, unit(torch.randn(max(starts - p, 0), p, generator=g, device=dev))])    # random starts once the eigenvectors are used up
    res = []
    for b0 in range(0, starts, batch):
        n = n0[b0:b0 + batch]; B = len(n); c = None
        for part, iters in ((1, 100), (2, 30)):                                # cells follow the climbed normal
            ci, ct = cells(A, At, unit(n / sd), K, g)
            cs = grid[:, None].expand(-1, B) if part == 1 else torch.cat([c[None], grid[:, None].expand(-1, B)])
            c = cs.gather(0, torch.stack([crease(T, Y, ci, K, n, x) for x in cs]).argmax(0)[None])[0]              # the score over c has two peaks: scan again
            n, c, J = climb(T, Y, ci, K, n, c, iters)
        null = torch.stack([crease(Tt, Yt, ct, K, unit(torch.randn(B, p, generator=g, device=dev)), torch.zeros(B, device=dev)) for _ in range(40)])
        res.append((n, c, (crease(Tt, Yt, ct, K, n, c) - null.mean(0)) / null.std(0, correction=0)))
    n, c, z = [torch.cat(x) for x in zip(*res)]; nn, cc, kept = n.double().cpu().numpy(), c.double().cpu().numpy(), []
    for i in z.argsort(descending=True).tolist():                             # one fold per crease
        if len(kept) < keep and not any(abs(nn[i] @ nn[j]) > same and abs(cc[i] - np.sign(nn[i] @ nn[j]) * cc[j]) < 0.3 for j in kept):
            kept.append(i)
    return n[kept], c[kept], z[kept]


class Block:
    """The two subspaces of a strict block, and the joint fit of all shifts for given creases.
    N, c: creases in the whitened normal coordinates (float64 tensors)."""
    def __init__(self, X, Xtest, d, normal=None):
        """normal: orthonormal basis (D x d) of the normal subspace; None: PCA's top d directions."""
        self.mu = X.mean(0); C = np.cov(X.T); self.d = d; q = X.shape[1] - d
        Bn = np.linalg.eigh(C)[1][:, -d:] if normal is None else normal
        lam, U = np.linalg.eigh(Bn.T @ C @ Bn); Q = np.eye(len(C)) - Bn @ Bn.T                         # principal directions inside each subspace
        V = np.c_[np.linalg.eigh(Q @ C @ Q)[1][:, d:], Bn @ U]
        V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])                                 # fixed signs: saved creases refer to this basis
        self.Vy, self.Vt, self.sd = V[:, :q], V[:, q:], np.sqrt(lam)
        A, At = [f64((Q - self.mu) @ self.Vt) for Q in (X, Xtest)]; sd = f64(self.sd)
        self.A, self.At, self.T, self.Tt = A.float(), At.float(), (A / sd).float(), (At / sd).float()   # normal coordinates, raw and whitened
        self.Y, self.Yt = f64((X - self.mu) @ self.Vy), f64((Xtest - self.mu) @ self.Vy)                # shift coordinates
        one = lambda Q: torch.cat([torch.ones(len(Q), 1, dtype=torch.float64, device=dev), Q], 1)
        self.F, self.Ft = one(A / sd), one(At / sd)                                                     # straight-line background
        self.Fi = torch.linalg.solve(self.F.T @ self.F, self.F.T); self.Cy = self.Fi @ self.Y; self.Yl = self.Y - self.F @ self.Cy

    def hinges(self, F, N, c):
        return torch.relu(F[:, 1:] @ N.T - c)

    def fit(self, N, c, ridge=1e-6):
        """All shifts at once, by least squares on all hinges and the normal coordinates. Returns the shifts
        (rows, in the shift coordinates), the straight-line part that goes with them, and what is left of
        the shift coordinates of the fitting and the held-out points."""
        if not len(c):
            return torch.zeros(0, self.Y.shape[1], dtype=torch.float64, device=dev), self.Cy, self.Yl, self.Yt - self.Ft @ self.Cy
        R = self.hinges(self.F, N, c); Cr = self.Fi @ R; R0 = R - self.F @ Cr; H = R0.T @ R0
        S = torch.linalg.solve(H + ridge * torch.trace(H) / len(H) * torch.eye(len(H), dtype=torch.float64, device=dev), R0.T @ self.Yl)
        L = self.Cy - Cr @ S
        return S, L, self.Yl - R0 @ S, self.Yt - self.Ft @ L - self.hinges(self.Ft, N, c) @ S

    def error(self, N, c, Xtest, ridge=1e-6):
        """The metric (sheet_controls.reconstruction_error) for this block: undo every hinge minus its own
        straight-line part, keep the top d principal directions of the unfolded fitting points, fold back,
        compare with the test points. Share of the test variance that is lost."""
        S = self.fit(N, c, ridge)[0]; s = self.F[:, 1:] @ N.T - c
        P = lambda Q: torch.cat([f64((Q - self.mu) @ self.Vy), f64((Q - self.mu) @ self.Vt)], 1)       # shift, then normal coordinates
        q = self.Y.shape[1]; sd = f64(self.sd); Zf, Zt = torch.cat([self.Y, self.A.double()], 1), P(Xtest)
        if len(c):
            sc = s - s.mean(0); beta = (sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)
            bend = lambda Z: (torch.relu(Z[:, q:] / sd @ N.T - c) - beta * (Z[:, q:] / sd @ N.T - c)) @ S
        else:
            bend = lambda Z: 0.0
        Uf, Ut = Zf.clone(), Zt.clone(); Uf[:, :q] -= bend(Zf); Ut[:, :q] -= bend(Zt)
        m = Uf.mean(0); B = torch.linalg.eigh(torch.cov(Uf.T))[1][:, -self.d:]
        Zh = (Ut - m) @ B @ B.T + m; Zh[:, :q] += bend(Zh)
        return float(((Zh - Zt) ** 2).sum() / ((Zt - Zt.mean(0)) ** 2).sum())

    def ops(self, N, c, ridge=1e-6):
        """The block as undo operations for sheet_controls.refold / reconstruction_error (NumPy): every hinge
        minus its own straight-line part, as two folds. They all commute."""
        S = self.fit(N, c, ridge)[0].cpu().numpy(); s = (self.F[:, 1:] @ N.T - c); sc = s - s.mean(0)
        beta = ((sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)).cpu().numpy(); N, c, out = N.cpu().numpy(), c.cpu().numpy(), []
        for j in range(len(c)):
            n = self.Vt @ (N[j] / self.sd); cc = c[j] + self.mu @ n; u = self.Vy @ S[j]
            out += [(n, cc, (1 - beta[j]) * u), (-n, -cc, beta[j] * u)]
        return out


def peel_block(X, Xheld, folds, d, budget=1.0, normal=None, starts=None, K=None, same=0.95, seed=0, verbose=True, batch=512):
    """A block of `folds` folds. budget: climbs per kept fold; 1 keeps every start of a round, 2 the better
    half by the statistic on the held-out points Xheld, and so on. normal: basis of the normal subspace;
    None: PCA's. starts: climbs per round, default d.
    Returns the block, the creases N, c in its whitened normal coordinates, and the folds added per round."""
    B = Block(X, Xheld, d, normal); K = K or max(20, len(Xheld) // 64); starts = starts or d; sizes = []
    N, c = torch.zeros(0, d, dtype=torch.float64, device=dev), torch.zeros(0, dtype=torch.float64, device=dev)
    while len(c) < folds:
        t0 = time.time(); _, _, E, Et = B.fit(N, c)
        lam, W = torch.linalg.eigh(torch.cov(E.T)); ok = lam > 1e-10 * lam.max(); W = W[:, ok] / lam[ok].sqrt()      # whiten what is left
        Y, Yt = ((E - E.mean(0)) @ W).float(), ((Et - E.mean(0)) @ W).float()
        n, cn, z = creases(B.T, Y, B.A, B.Tt, Yt, B.At, f32(B.sd), K, starts, min(max(round(starts / budget), 1), folds - len(c)), seed + 7919 * len(sizes), same, batch)
        N, c = torch.cat([N, n.double()]), torch.cat([c, cn.double()]); sizes.append(len(cn))
        if verbose:
            print(f"  round {len(sizes)}: {len(cn)} of {starts} starts kept (z {z.min():.0f} to {z.max():.0f}); {len(c)} folds  [{time.time() - t0:.1f}s]", flush=True)
    return B, N, c, sizes
