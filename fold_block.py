"""One strict block of parallel folds, built directly, on the GPU (needs torch: uv sync --extra baselines).

One split for all rounds: the shifts span the D - d lowest-variance principal directions of the data,
the normals lie in the other d, so n_j . v_i = 0 for every pair and the thick coordinates never move.
The block is  thin = b + L thick + sum_j v_j relu(n_j . thick - c_j).

A round (the four steps of fold_layers.peel_layers, with every start climbed at once):
 1. start directions: eigenvectors of the thin x thick x thick third moments within cells
 2. climb the crease statistic from every start
 3. keep every candidate that passes on held-out points, one per crease; fit all shifts of the block,
    old and new, in one regression; re-test each new fold on held-out points with all others undone,
    drop the weakest that fails, refit, until all pass
 4. the next round looks for creases in what the block leaves of the thin coordinates

crease() is the statistic of kinkc.c (fold_layers.kink) for many candidates in one pass.
"""
import time

import numpy as np
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
unit = lambda n: n / n.norm(dim=-1, keepdim=True)
f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
f64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)


def crease(T, Y, ci, K, n, c, grad=False, residual=False):
    """Gain of one hinge relu(s - c), s = n . thick, common to all cells, in the thin coordinates Y, on top of
    1, s, s^2 fitted in every cell. T: (N, p) whitened thick coordinates, Y: (N, q) whitened thin ones,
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
    """Cells of the position inside the slice: k-means of the thick coordinates A without their part along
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
    """Eigenvectors (columns, strongest first) of the sum over thin directions a of M_a^2,
    M_a = E[thick thick^T thin_a] with thick and thin centred within cells of the thick coordinates."""
    p = T.shape[1]; g0 = cells(A, A[:1], torch.zeros(1, p, device=dev), K, g)[0][:, 0]
    cnt = torch.zeros(K, device=dev).scatter_add(0, g0, torch.ones(len(g0), device=dev)).clamp(min=1)[:, None]
    dm = lambda Q: Q - (torch.zeros(K, Q.shape[1], device=dev).index_add(0, g0, Q) / cnt)[g0]
    Tc, Yc = dm(T), dm(Y); S = torch.zeros(p, p, dtype=torch.float64, device=dev)
    for a in range(0, Y.shape[1], chunk):
        Ya = Yc[:, a:a + chunk]; M = (Tc.T @ (Ya[:, :, None] * Tc[:, None, :]).reshape(len(T), -1)).reshape(p, Ya.shape[1], p).permute(1, 0, 2).double() / len(T)
        S += (M @ M).sum(0)
    return torch.linalg.eigh(S)[1].flip(1).float()


def creases(T, Y, A, Tt, Yt, At, sd, K, starts, seed, z_min, same, batch=512):
    """Steps 1 to 3a of a round. Returns the kept candidates, best first: normals (k, p) and offsets (k,) in the
    whitened thick coordinates, their held-out cells (Nt, k), null mean and spread, z; and how many passed."""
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
        m0, s0 = null.mean(0), null.std(0, correction=0)
        res.append((n, c, ct, m0, s0, (crease(Tt, Yt, ct, K, n, c) - m0) / s0))
    n, c, ct, m0, s0, z = [torch.cat(x, dim) for x, dim in zip(zip(*res), (0, 0, 1, 0, 0, 0))]
    order = [int(i) for i in z.argsort(descending=True) if z[i] >= z_min]; keep = []
    nn, cc = n.double().cpu().numpy(), c.double().cpu().numpy()
    for i in order:                                                           # one candidate per crease
        if not any(abs(nn[i] @ nn[j]) > same and abs(cc[i] - np.sign(nn[i] @ nn[j]) * cc[j]) < 0.3 for j in keep):
            keep.append(i)
    return n[keep], c[keep], ct[:, keep], m0[keep], s0[keep], z[keep], len(order)


class Block:
    """The fixed split of a strict block, and the joint fit of all shifts for given creases.
    N, c: creases in the whitened thick coordinates (float64 tensors)."""
    def __init__(self, X, Xtest, d):
        self.mu = X.mean(0); lam, V = np.linalg.eigh(np.cov(X.T)); self.d = d; q = X.shape[1] - d
        V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])                                 # fixed signs: saved creases refer to this basis
        self.Vy, self.Vt, self.sd = V[:, :q], V[:, q:], np.sqrt(lam[q:])
        A, At = [f64((Q - self.mu) @ self.Vt) for Q in (X, Xtest)]; sd = f64(self.sd)
        self.A, self.At, self.T, self.Tt = A.float(), At.float(), (A / sd).float(), (At / sd).float()   # thick coordinates, raw and whitened
        self.Y, self.Yt = f64((X - self.mu) @ self.Vy), f64((Xtest - self.mu) @ self.Vy)                # thin coordinates
        one = lambda Q: torch.cat([torch.ones(len(Q), 1, dtype=torch.float64, device=dev), Q], 1)
        self.F, self.Ft = one(A / sd), one(At / sd)                                                     # straight-line background
        self.Fi = torch.linalg.solve(self.F.T @ self.F, self.F.T); self.Cy = self.Fi @ self.Y; self.Yl = self.Y - self.F @ self.Cy

    def hinges(self, F, N, c):
        return torch.relu(F[:, 1:] @ N.T - c)

    def fit(self, N, c, ridge=1e-6):
        """All shifts at once, by least squares on all hinges and the thick coordinates. Returns the shifts
        (rows, in the thin coordinates), the straight-line part that goes with them, and what is left of
        the thin coordinates of the fitting and the held-out points."""
        if not len(c):
            return torch.zeros(0, self.Y.shape[1], dtype=torch.float64, device=dev), self.Cy, self.Yl, self.Yt - self.Ft @ self.Cy
        R = self.hinges(self.F, N, c); Cr = self.Fi @ R; R0 = R - self.F @ Cr; H = R0.T @ R0
        S = torch.linalg.solve(H + ridge * torch.trace(H) / len(H) * torch.eye(len(H), dtype=torch.float64, device=dev), R0.T @ self.Yl)
        L = self.Cy - Cr @ S
        return S, L, self.Yl - R0 @ S, self.Yt - self.Ft @ L - self.hinges(self.Ft, N, c) @ S

    def error(self, N, c, Xtest, ridge=1e-6):
        """The metric of fold_slices.reconstruction_error for this block: undo every hinge minus its own
        straight-line part, keep the top d principal directions of the unfolded fitting points, fold back,
        compare with the test points. Share of the test variance that is lost."""
        S = self.fit(N, c, ridge)[0]; s = self.F[:, 1:] @ N.T - c
        P = lambda Q: torch.cat([f64((Q - self.mu) @ self.Vy), f64((Q - self.mu) @ self.Vt)], 1)       # thin, then thick coordinates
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
        """The block as undo operations for fold_slices.refold / reconstruction_error (NumPy): every hinge
        minus its own straight-line part, as two folds. They all commute."""
        S = self.fit(N, c, ridge)[0].cpu().numpy(); s = (self.F[:, 1:] @ N.T - c); sc = s - s.mean(0)
        beta = ((sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)).cpu().numpy(); N, c, out = N.cpu().numpy(), c.cpu().numpy(), []
        for j in range(len(c)):
            n = self.Vt @ (N[j] / self.sd); cc = c[j] + self.mu @ n; u = self.Vy @ S[j]
            out += [(n, cc, (1 - beta[j]) * u), (-n, -cc, beta[j] * u)]
        return out


def peel_block(X, Xtest, rounds, d, starts=32, K=None, z_min=8.0, same=0.95, seed=0, verbose=True, info=None, batch=512, thin="white"):
    """Returns the block, the creases N, c in its whitened thick coordinates, and the folds added per round.
    thin: how the thin directions count as evidence. 'white': what is left of them, whitened, so every
    direction counts the same; 'data': in the units of the data, so a direction counts by its variance."""
    B = Block(X, Xtest, d); K = K or max(20, len(Xtest) // 64); sizes = []
    N, c = torch.zeros(0, d, dtype=torch.float64, device=dev), torch.zeros(0, dtype=torch.float64, device=dev)
    for it in range(rounds):
        t0 = time.time(); _, _, E, Et = B.fit(N, c)
        lam, W = torch.linalg.eigh(torch.cov(E.T)); ok = lam > 1e-10 * lam.max()
        W = W[:, ok] / lam[ok].sqrt() if thin == "white" else torch.eye(E.shape[1], dtype=torch.float64, device=dev) / lam.mean().sqrt()
        Y, Yt = ((E - E.mean(0)) @ W).float(), ((Et - E.mean(0)) @ W).float()
        n, cn, ct, m0, s0, z, n_pass = creases(B.T, Y, B.A, B.Tt, Yt, B.At, f32(B.sd), K, starts, seed + 7919 * it, z_min, same, batch)
        on = torch.arange(len(cn), device=dev); k0 = len(c)
        if len(cn):
            Na, ca = torch.cat([N, n.double()]), torch.cat([c, cn.double()])
            R, Rt = B.hinges(B.F, Na, ca), B.hinges(B.Ft, Na, ca)
            Er = crease(B.Tt, Yt, ct, K, n, cn, residual=True)[1].double()
            Gt, Bt, dt = Er.T @ Rt, Er.T @ Yt.double(), (Er ** 2).sum(0)
            R0 = R - B.F @ (B.Fi @ R); HH, HY = R0.T @ R0, R0.T @ Y.double(); eye = torch.eye(len(HH), dtype=torch.float64, device=dev)
            while len(on):
                ix = torch.cat([torch.arange(k0, device=dev), k0 + on])
                Vj = torch.linalg.solve(HH[ix][:, ix] + 1e-6 * torch.trace(HH) / len(HH) * eye[ix][:, ix], HY[ix])
                Gn = Gt[on][:, ix].clone(); Gn[torch.arange(len(on)), k0 + torch.arange(len(on))] = 0.0
                zj = (((Bt[on] - Gn @ Vj) ** 2).sum(1) / dt[on] - m0[on]) / s0[on]
                w = int(zj.argmin())
                if zj[w] >= z_min:
                    break
                on = torch.cat([on[:w], on[w + 1:]])
        if not len(on):
            if verbose:
                print(f"  round {it + 1}: no fold passes: stop  [{time.time() - t0:.0f}s]", flush=True)
            break
        N, c = torch.cat([N, n[on].double()]), torch.cat([c, cn[on].double()]); sizes.append(len(on))
        if info is not None:
            info.append(dict(z=zj.cpu().numpy(), n_pass=n_pass, n_distinct=len(cn), n_kept=len(on), seconds=time.time() - t0))
        if verbose:
            print(f"  round {it + 1}: {n_pass} of {starts} starts pass, {len(cn)} distinct, {len(on)} kept after the joint fit (z {zj.min():.0f} to {zj.max():.0f}); "
                  f"{len(c)} folds  [{time.time() - t0:.1f}s]", flush=True)
    return B, N, c, sizes
