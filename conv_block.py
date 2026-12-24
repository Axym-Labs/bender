"""One strict block of parallel folds, the same at every place of an image.

An image is a map of places, G x G, `stride` pixels apart, with C = colours x stride^2 channels each. A position is a map t of M numbers per place.
The sheet is
    g(t) = b + t * L + sum_j v_j * relu(n_j * t - c_j)          (* : convolution over places, wrapped around at the borders)
Folds read the map t in a window of 3 x 3 places; the windows of L and v_j in the image may have any size and overlap. No fold changes t, so
all folds commute. At every place, every shift is exactly perpendicular to the filters that t is read with, so the block can be undone.

Everything that repeats over places splits into independent parts per spatial frequency: the regression of the shifts, the normal
subspace, the linear reading, the average system of the encoder. Otherwise as fold_block.py.
"""
import torch

from fold_block import dev


class ConvBlock:
    def __init__(self, stride=4, numbers=4, size=32, colours=3, seed=0):
        self.p, self.M, self.G, self.C = stride, numbers, size // stride, colours * stride ** 2; self.g = torch.Generator(device=dev).manual_seed(seed); self.size, self.colours = size, colours
        self.w = torch.full((self.G // 2 + 1,), 2.0, device=dev); self.w[0] = 1.0; self.w[-1] = 1.0 if self.G % 2 == 0 else 2.0                                      # how often each stored frequency counts
        self.N, self.c = torch.zeros(0, 9 * numbers, device=dev), torch.zeros(0, device=dev)

    # ---------------------------------------------------------------- places, windows, frequencies
    def places(self, X):
        G, p = self.G, self.p; return X.reshape(-1, self.colours, G, p, G, p).permute(0, 2, 4, 1, 3, 5).reshape(-1, G, G, self.C)

    def pixels(self, P):
        G, p = self.G, self.p; return P.reshape(-1, G, G, self.colours, p, p).permute(0, 3, 1, 4, 2, 5).reshape(-1, self.colours * self.size ** 2)

    F = staticmethod(lambda a: torch.fft.rfft2(a, dim=(1, 2), norm="ortho"))
    I = lambda self, a: torch.fft.irfft2(a, s=(self.G, self.G), dim=(1, 2), norm="ortho")
    around = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]

    def window(self, t):
        """for every place the numbers of its 3 x 3 surroundings"""
        return torch.cat([torch.roll(t, s, (1, 2)) for s in self.around], 3)

    def unwindow(self, q):
        """the transpose of window"""
        return sum(torch.roll(a, (-s[0], -s[1]), (1, 2)) for a, s in zip(q.split(self.M, 3), self.around))

    # ---------------------------------------------------------------- the block
    def folds(self, t):
        s = self.window(t) @ self.N.T - self.c; on = (s > 0).float(); return s * on, on

    def decode(self, t):
        h, on = self.folds(t); y = torch.einsum("nabm,abmc->nabc", self.F(t), self.L)
        if len(self.c):
            y = y + torch.einsum("nabk,abkc->nabc", self.F(h - self.h0), self.V)
        return self.b + self.I(y), on

    def back(self, r, on):
        f = self.F(r); q = self.I(torch.einsum("nabc,abmc->nabm", f, self.L.conj()))
        return q if not len(self.c) else q + self.unwindow((self.I(torch.einsum("nabc,abkc->nabk", f, self.V.conj())) * on) @ self.N)

    def slope(self, p, on):
        y = torch.einsum("nabm,abmc->nabc", self.F(p), self.L); return self.I(y if not len(self.c) else y + torch.einsum("nabk,abkc->nabc", self.F((self.window(p) @ self.N.T) * on), self.V))

    def coordinates(self, x):
        return self.I(torch.einsum("nabc,abcm->nabm", self.F(x - self.b), self.read))

    def encode(self, X, outer=1, inner=2, chunk=2000):
        """X: images as places. As fold_block.Block.encode, for the whole map of an image at once."""
        out, dot = [], lambda a, b: (a * b).sum((1, 2, 3), keepdim=True); pre = lambda r: self.I(torch.einsum("nabm,abmk->nabk", self.F(r), self.P))
        for x in X.split(chunk):
            t = self.coordinates(x)
            for _ in range(outer):
                y, on = self.decode(t); r = self.back(x - y, on); dt = torch.zeros_like(t); z = pre(r); p, rz = z, dot(r, z)
                for _ in range(inner):
                    q = self.back(self.slope(p, on), on); a = rz / dot(p, q).clamp(min=1e-20); dt, r = dt + a * p, r - a * q; z = pre(r); new = dot(r, z); p, rz = z + new / rz.clamp(min=1e-20) * p, new
                t = t + dt
            out.append(t)
        return torch.cat(out)

    def lost(self, X, chunk=2000, **k):
        """squared error after encoding and decoding, over the squared images (which are relative to the mean image)"""
        return float(sum(((x - self.decode(self.encode(x, **k))[0]) ** 2).double().sum() for x in X.split(chunk)) / (X ** 2).double().sum())

    def unfold(self, x, sign=-1.0):
        """undo the folds: exact, they depend on the numbers read alone and move only what is not read"""
        h = self.folds(self.coordinates(x))[0]; return x + sign * self.I(torch.einsum("nabk,abkc->nabc", self.F(h - self.h0), self.V))

    def fold(self, x):
        return self.unfold(x, 1.0)

    # ---------------------------------------------------------------- the regressions
    def fit(self, X, T, ridge=1e-6, chunk=2000):
        M, k = self.M, len(self.c); z64 = torch.complex128; self.b = X.mean((0, 1, 2)); self.h0 = sum(self.folds(t)[0].sum((0, 1, 2)) for t in T.split(chunk)) / T[..., 0].numel() if k else torch.zeros(0, device=dev)
        phi = lambda t: self.F(torch.cat([t, self.folds(t)[0] - self.h0], 3)).permute(1, 2, 0, 3); Gm = R = E = 0
        for x, t in zip(X.split(chunk), T.split(chunk)):
            f, y = phi(t), self.F(x - self.b).permute(1, 2, 0, 3); Gm, R = Gm + (f.mH @ f).to(z64), R + (f.mH @ y).to(z64)
        I = torch.eye(M + k, device=dev, dtype=z64); tr = Gm.diagonal(dim1=2, dim2=3).real.mean((2,))[..., None, None]; W = torch.cholesky_solve(R, torch.linalg.cholesky(Gm + ridge * tr * I)); Fl = torch.linalg.solve(Gm[..., :M, :M], torch.cat([Gm[..., :M, M:], R[..., :M, :]], 3)); V = W[..., M:, :]; Wf = W.to(torch.complex64)
        for x, t in zip(X.split(chunk), T.split(chunk)):
            e = self.F(x - self.b).permute(1, 2, 0, 3) - phi(t) @ Wf; E = E + (e.mH @ e).to(z64)
        bend = Gm[..., M:, M:] - Gm[..., M:, :M] @ Fl[..., :k]; S = (V.mH @ bend @ V + E) / len(X); one = torch.eye(self.C, device=dev, dtype=z64); S = S + 1e-5 * S.diagonal(dim1=2, dim2=3).real.mean((0, 1, 2)) * one
        Q = torch.linalg.qr(torch.linalg.solve(S, Fl[..., k:].mH))[0]; W = W - W @ Q @ Q.mH; W[..., :M, :] += torch.linalg.solve(Gm[..., :M, :M], R[..., :M, :] @ Q) @ Q.mH
        self.L, self.V, self.read = W[..., :M, :].to(torch.complex64), W[..., M:, :].to(torch.complex64), (Q @ torch.linalg.inv(W[..., :M, :] @ Q)).to(torch.complex64); self.Q = Q.to(torch.complex64)
        J, H = W[..., :M, :], 0                                                                   # average system: mean slope, and folds going on and off independently at every place
        if k:
            d = torch.zeros(M, self.G, self.G, M, device=dev); d[torch.arange(M), 0, 0, torch.arange(M)] = 1.0; K = torch.fft.rfft2(self.window(d) @ self.N.T, dim=(1, 2)).permute(1, 2, 0, 3).to(z64); on = torch.cat([self.folds(t)[1].mean((0, 1, 2))[None] for t in T[:8000].split(chunk)]).mean(0).double()
            v2 = ((W[..., M:, :].abs() ** 2).sum(3) * self.w[None, :, None]).sum((0, 1)) / self.G ** 2; J = J + (K * on) @ W[..., M:, :]; H = (K * (on * (1 - on) * v2)) @ K.mH
        A = J @ J.mH + H; self.P = torch.linalg.inv(A + 1e-8 * A.diagonal(dim1=2, dim2=3).real.mean() * torch.eye(M, device=dev, dtype=z64)).to(torch.complex64)

    def start(self, T, k):
        """k creases in random directions of the 3 x 3 window, each through the window of a random place"""
        n = torch.randn(k, 9 * self.M, generator=self.g, device=dev); self.N = n / n.norm(dim=1, keepdim=True); u = self.window(T[torch.randint(len(T), (k,), generator=self.g, device=dev)]); a = torch.randint(self.G, (2, k), generator=self.g, device=dev); self.c = (u[torch.arange(k), a[0], a[1]] * self.N).sum(1)

    def turn(self, X, T, images=4000, solves=5):
        """all creases by one regression, as fold_block.Block.turn; every place of the sampled images counts"""
        ix = torch.randint(len(X), (images,), generator=self.g, device=dev); t, x = T[ix], X[ix]; k, M = len(self.c), self.M; h, on = self.folds(t); U = torch.cat([self.window(t), -torch.ones_like(t[..., :1])], 3); E = self.F(x - self.decode(t)[0]).permute(1, 2, 0, 3)
        f = self.F(torch.cat([t, h - self.h0], 3)).permute(1, 2, 0, 3); Gm = (f.mH @ f).to(torch.complex128); I = torch.eye(M + k, device=dev, dtype=torch.complex128); tr = Gm.diagonal(dim1=2, dim2=3).real.mean(2)[..., None, None]; R = torch.linalg.cholesky(Gm + 1e-5 * tr * I); B = f @ torch.linalg.solve_triangular(R, I.expand_as(R), upper=False).mH.to(torch.complex64); del f, h
        free = lambda e: e - B @ (B.mH @ e); V = self.V; v2 = ((V.abs() ** 2).sum(3) * self.w[None, :, None]).sum((0, 1)) / self.G ** 2; prior = float((self.I(E.permute(2, 0, 1, 3)) ** 2).mean()) * images / len(X); u = U.reshape(-1, 9 * M + 1); o = on.reshape(-1, k)
        back = lambda e: (self.I((free(e) @ V.mH).permute(2, 0, 1, 3)) * on).reshape(-1, k).T @ u
        H = sum(a.T @ (b[:, :, None] * b[:, None, :]).reshape(len(b), -1) for a, b in zip(o.split(20000), u.split(20000))).reshape(k, 9 * M + 1, 9 * M + 1) * v2[:, None, None]; low = torch.full((9 * M + 1,), 1e-6 * len(u) * float(v2.mean()) + 1e-20, device=dev); low[-1] = prior + 1e-20
        Mi = torch.linalg.inv((H + torch.diag_embed(1e-4 * H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True) + low)).double()).float(); pre = lambda r: (Mi @ r[:, :, None])[..., 0]
        def apply(y): z = back(self.F((U @ y.T) * on).permute(1, 2, 0, 3) @ V); z[:, -1] += prior * y[:, -1]; return z
        r = back(E); r[:, -1] -= prior * self.c; y = torch.zeros_like(r); z = pre(r); p, rz = z, (r * z).sum()
        for _ in range(solves):
            q = apply(p); a = (p * q).sum()
            if not a > 0:
                break
            a = rz / a; y, r = y + a * p, r - a * q; z = pre(r); new = (r * z).sum(); p, rz = z + new / rz * p, new
        N = self.N + y[:, :-1]; l = N.norm(dim=1).clamp(min=1e-20); self.N, self.c = N / l[:, None], (self.c + y[:, -1]) / l

    def whiten(self, T):
        """the M numbers of a place back to mean 0 and covariance 1, over all places; creases carried along"""
        m = T.mean((0, 1, 2)); q = (T - m).reshape(-1, self.M).double(); L = torch.linalg.cholesky(q.T @ q / len(q) + 1e-12 * torch.eye(self.M, device=dev, dtype=torch.float64)).float()
        if len(self.c):
            N = (self.N.reshape(-1, 9, self.M) @ L).reshape(len(self.c), -1); l = N.norm(dim=1); self.c = (self.c - self.N @ m.repeat(9)) / l; self.N = N / l[:, None]
        return (T - m) @ torch.linalg.inv(L).T


def fit_conv_block(X, folds, stride=4, numbers=4, rounds=60, flat=10, seed=0, report=None):
    """X: images (n, colours x size^2) relative to their mean image. As fold_block.fit_block: a flat sheet settles, then all folds are added."""
    B = ConvBlock(stride, numbers, seed=seed); X = B.places(X); T = X @ torch.linalg.qr(torch.randn(B.C, numbers, generator=B.g, device=dev))[0]; T = B.whiten(T); B.fit(X, T)
    for i in range(flat):
        T = B.whiten(B.encode(X)); B.fit(X, T)
    if report:
        report(0, B)
    if folds:
        B.start(T, folds); B.fit(X, T)
        for i in range(1, rounds + 1):
            T = B.whiten(B.encode(X)); B.fit(X, T); B.turn(X, T); B.fit(X, T)
            if report:
                report(i, B)
    return B
