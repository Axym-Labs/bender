"""One strict block of parallel folds, built forward: found from statistics of the data, on the GPU.

All normals lie in the normal subspace (d dimensions), all shifts in the shift subspace, orthogonal to
it, so n_j . v_i = 0 for every pair and the normal coordinates never move. The block is
    shift coordinates = b + L normal coordinates + sum_j v_j relu(n_j . normal coordinates - c_j).
Both subspaces are chosen from the data, together with the folds (Block.update): PCA's choice, the top d
principal directions for the normals, is only where they start.

The block has a set number of folds. A round:
 1. start directions: eigenvectors of the shift x normal x normal third moments within cells
 2. climb the crease statistic from every start; every start gives one fold
 3. fit all shifts of the block, old and new, in one regression; the next round looks for creases in
    what the block leaves of the shift coordinates
 4. climb every fold of the block again with all others undone (reclimb), as often as the search budget says:
    more compute, better folds
 5. re-estimate both subspaces: place every point at its nearest position on the folded sheet, and regress
    these positions on the data; the directions that read them off span the new normal subspace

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


def climb(gain, n, c, iters, reach=1.6):
    """Local ascent of gain(n, c) -> (J, dJ/dn, dJ/dc), one value per candidate, on the unit sphere of n and in
    c (at most `reach` from 0), each candidate with its own step: a step that gains is taken and the step grows,
    one that does not is halved."""
    n = unit(n); B = len(n); step = torch.full((B,), 0.1, device=dev); moves = torch.zeros(B, device=dev)
    J, gn, gc = gain(n, c)
    for _ in range(3 * iters):
        gt = gn - (gn * n).sum(1, keepdim=True) * n; norm = torch.sqrt((gt * gt).sum(1) + gc * gc)
        live = (norm > 1e-12) & (step > 1e-6) & (moves < iters)
        if not live.any():
            break
        w = (step / norm.clamp(min=1e-12))
        n2, c2 = unit(n + w[:, None] * gt), (c + w * gc).clamp(-reach, reach)
        J2, gn2, gc2 = gain(n2, c2)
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
            n, c, J = climb(lambda a, b: crease(T, Y, ci, K, a, b, grad=True), n, c, iters)
        null = torch.stack([crease(Tt, Yt, ct, K, unit(torch.randn(B, p, generator=g, device=dev)), torch.zeros(B, device=dev)) for _ in range(40)])
        res.append((n, c, (crease(Tt, Yt, ct, K, n, c) - null.mean(0)) / null.std(0, correction=0).clamp(min=1e-12)))
    n, c, z = [torch.cat(x) for x in zip(*res)]; nn, cc, kept = n.double().cpu().numpy(), c.double().cpu().numpy(), []
    for i in z.argsort(descending=True).tolist():                             # one fold per crease
        if len(kept) < keep and not any(abs(nn[i] @ nn[j]) > same and abs(cc[i] - np.sign(nn[i] @ nn[j]) * cc[j]) < 0.3 for j in kept):
            kept.append(i)
    return n[kept], c[kept], z[kept]


class Block:
    """The two subspaces of a strict block, and the joint fit of all shifts for given creases.
    X, Xtest: fitting and held-out points (float64 tensors). N, c: creases in the whitened normal coordinates."""
    def __init__(self, X, Xtest, d, normal=None):
        """normal: basis (D x d) of the normal subspace; None: PCA's top d directions."""
        self.X, self.Xtest, self.d, self.mu = X, Xtest, d, X.mean(0); self.C = C = torch.cov(X.T); q = len(C) - d
        Bn = torch.linalg.eigh(C)[1][:, -d:] if normal is None else torch.linalg.qr(normal)[0]
        lam, U = torch.linalg.eigh(Bn.T @ C @ Bn); O = torch.linalg.qr(Bn, mode="complete")[0][:, d:]     # principal directions inside each subspace
        V = torch.cat([O @ torch.linalg.eigh(O.T @ C @ O)[1], Bn @ U], 1)
        V = V * torch.sign(V.gather(0, V.abs().argmax(0)[None]))                                       # fixed signs
        self.Vy, self.Vt, self.sd = V[:, :q], V[:, q:], lam.sqrt()
        A, At = (X - self.mu) @ self.Vt, (Xtest - self.mu) @ self.Vt
        self.A, self.At, self.T, self.Tt = A.float(), At.float(), (A / self.sd).float(), (At / self.sd).float()   # normal coordinates, raw and whitened
        self.Y, self.Yt = (X - self.mu) @ self.Vy, (Xtest - self.mu) @ self.Vy                         # shift coordinates
        self.F, self.Ft = self.line(A), self.line(At)                                                  # straight-line background
        self.Fi = torch.linalg.solve(self.F.T @ self.F, self.F.T); self.Cy = self.Fi @ self.Y; self.Yl = self.Y - self.F @ self.Cy

    def line(self, A):
        return torch.cat([torch.ones(len(A), 1, dtype=torch.float64, device=dev), A / self.sd], 1)

    def hinges(self, F, N, c):
        return torch.relu(F[:, 1:] @ N.T - c)

    def ambient(self, N, c):
        """creases n . x = c in the coordinates of the data, from the block's whitened normal coordinates"""
        n = (N / self.sd) @ self.Vt.T; return n, c + n @ self.mu

    def inside(self, n, c):
        """the reverse; the part of a normal outside the block's normal subspace is dropped"""
        return (n @ self.Vt) * self.sd, c - n @ self.mu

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

    def kept(self, N, c, X):
        """Share of the variance of X lost when a point is kept as its d normal coordinates and the block gives
        the shift coordinates from them."""
        S, L, _, _ = self.fit(N, c); F = self.line((X - self.mu) @ self.Vt)
        return float((((X - self.mu) @ self.Vy - F @ L - self.hinges(F, N, c) @ S) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())

    def update(self, N, c, ridge=1e-4, chunk=500):
        """Both subspaces, re-estimated from the folds. The block is a folded sheet x = g(z), z the whitened
        normal coordinates. Every fitting point is placed at its nearest position on the sheet, z + dz with
        dz = (J J')^-1 J (x - g(z)), J the slopes of the sheet at z; dz is regressed on x, which turns the map
        x -> z and with it the normal subspace. The step is halved until the fitting error falls.
        Without folds PCA's subspaces do not move. Returns the new block, the same creases in it, and the step."""
        S, L, E, _ = self.fit(N, c); on = (self.hinges(self.F, N, c) > 0).float(); Nf, Sf, Lf, Ef, sd2 = N.float(), S.float(), L[1:].float(), E.float(), torch.diag(self.sd ** 2).float(); dz = []
        for i in range(0, len(Ef), chunk):
            J = Lf + (on[i:i + chunk, None, :] * Nf.T) @ Sf                                            # (points, d, shift directions)
            dz.append(torch.linalg.solve(J @ J.transpose(1, 2) + sd2, J @ Ef[i:i + chunk, :, None])[..., 0])
        dz = torch.cat(dz).double(); dz = dz - dz.mean(0); eye = torch.eye(len(self.C), dtype=torch.float64, device=dev)
        turn = torch.linalg.solve(self.C + ridge * torch.trace(self.C) / len(self.C) * eye, (self.X - self.mu).T @ dz / (len(dz) - 1))
        e0, t = float((E ** 2).sum()), 1.0
        while t > 0.02:
            M = self.Vt / self.sd + t * turn; B = Block(self.X, self.Xtest, self.d, M); n = N @ M.T; N1, c1 = B.inside(n, c + n @ self.mu)
            if float((B.fit(N1, c1)[2] ** 2).sum()) < e0:
                return B, N1, c1, t
            t /= 2
        return self, N, c, 0.0

    def error(self, N, c, Xtest, ridge=1e-6):
        """The metric (sheet_controls.reconstruction_error) for this block: undo every hinge minus its own
        straight-line part, keep the top d principal directions of the unfolded fitting points, fold back,
        compare with the test points. Share of the test variance that is lost."""
        S = self.fit(N, c, ridge)[0]; s = self.F[:, 1:] @ N.T - c
        P = lambda Q: torch.cat([(Q - self.mu) @ self.Vy, (Q - self.mu) @ self.Vt], 1)       # shift, then normal coordinates
        q = self.Y.shape[1]; sd = self.sd; Zf, Zt = P(self.X), P(Xtest)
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
        S = self.fit(N, c, ridge)[0]; s = self.F[:, 1:] @ N.T - c; sc = s - s.mean(0); beta = ((sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)).tolist()
        n, cc = self.ambient(N, c); n, cc, u, out = n.cpu().numpy(), cc.tolist(), (S @ self.Vy.T).cpu().numpy(), []
        for j in range(len(cc)):
            out += [(n[j], cc[j], (1 - beta[j]) * u[j]), (-n[j], -cc[j], beta[j] * u[j])]
        return out


def reclimb(B, N, c, iters=20, group=200, g=None, ridge=1e-6):
    """Every fold once more, with all others undone: ascent on how much of the shift coordinates its hinge
    explains beyond a straight line, which is what the fold takes off the fitting error. (The crease statistic
    finds folds: its parabola per cell keeps the density out of the evidence, but it is not what a fold is worth
    to the block.) A group of folds moves at once, then all shifts are refitted; a group that does not lower the
    fitting error stays as it was. Returns the creases and the share of groups that moved."""
    Ff, Fi = B.F.float(), B.Fi.float(); line = lambda h: h - Ff @ (Fi @ h); size = N.norm(dim=1); N, c, took = N / size[:, None], c / size, []
    R = B.hinges(B.F, N, c); R = R - B.F @ (B.Fi @ R); H, P, y2 = R.T @ R, R.T @ B.Yl, (B.Yl ** 2).sum()            # Block.fit, kept up to date for the folds that move

    def shifts(H, P):
        S = torch.linalg.solve(H + ridge * torch.trace(H) / len(H) * torch.eye(len(H), dtype=torch.float64, device=dev), P)
        return S, float(y2 - 2 * (S * P).sum() + (S * (H @ S)).sum())
    S, e = shifts(H, P)
    for ix in torch.randperm(len(c), generator=g, device=dev).split(group):
        Y, Si, own = (B.Yl.float() - R.float() @ S.float()), S[ix].float(), R[:, ix].float()             # what is left; own fold to put back: its bend, not its straight-line part

        def gain(n, c):
            n, c = n.detach().requires_grad_(), c.detach().requires_grad_(); h = line(torch.relu(B.T @ n.T - c))
            J = ((Y.T @ h + Si.T * (own * h).sum(0)) ** 2).sum(0) / (h * h).sum(0).clamp(min=1e-4 * len(h)); J.sum().backward()
            return J.detach(), n.grad, c.grad
        n1, c1, _ = climb(gain, N[ix].float(), c[ix].float(), iters, reach=10.0); n1, c1, R1, H1, P1 = unit(n1.double()), c1.double(), R.clone(), H.clone(), P.clone()
        r = B.hinges(B.F, n1, c1); r = r - B.F @ (B.Fi @ r); R1[:, ix] = r; h = R1.T @ r; H1[:, ix] = h; H1[ix] = h.T; P1[ix] = r.T @ B.Yl
        S1, e1 = shifts(H1, P1); took.append(e1 < e)
        if e1 < e:
            R, H, P, S, e = R1, H1, P1, S1, e1; N, c = N.index_copy(0, ix, n1), c.index_copy(0, ix, c1)
    return N, c, sum(took) / len(took)


def peel_block(X, Xheld, folds, d, budget=1, updates=1, normal=None, K=None, same=0.95, seed=0, batch=512, report=None):
    """A block of `folds` folds with a normal subspace of d dimensions.
    budget: the search budget, how often every fold of the block is climbed again after a round (step 4).
    updates: re-estimations of the two subspaces after every round (step 5).
    normal: basis of the normal subspace to start from; None: PCA's. report(round, block, N, c, steps) is
    called after every round. Returns the block and its creases N, c in the whitened normal coordinates."""
    B = Block(f64(X), f64(Xheld), d, None if normal is None else f64(normal)); K = K or max(20, len(Xheld) // 64); r = 0; g = torch.Generator(device=dev).manual_seed(seed)
    N, c = torch.zeros(0, d, dtype=torch.float64, device=dev), torch.zeros(0, dtype=torch.float64, device=dev)
    while len(c) < folds:
        _, _, E, Et = B.fit(N, c); lam, W = torch.linalg.eigh(torch.cov(E.T)); ok = lam > 1e-10 * lam.max(); W = W[:, ok] / lam[ok].sqrt()    # whiten what is left
        Y, Yt = ((E - E.mean(0)) @ W).float(), ((Et - E.mean(0)) @ W).float()
        n, cn, _ = creases(B.T, Y, B.A, B.Tt, Yt, B.At, B.sd.float(), K, d, min(d, folds - len(c)), seed + 7919 * r, same, batch)
        N, c, r, steps = torch.cat([N, n.double()]), torch.cat([c, cn.double()]), r + 1, []
        for _ in range(budget):
            N, c, _ = reclimb(B, N, c, g=g)
        while len(steps) < updates and 0.0 not in steps:
            B, N, c, t = B.update(N, c); steps.append(t)
        if report:
            report(r, B, N, c, steps)
    return B, N, c
