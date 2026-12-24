"""One strict block of parallel folds, the same at every place of an image: two convolutions.

With a stride of p pixels an image is a map of G x G places with C = colours x p^2 channels each. A position is a map t of M numbers per place. The
sheet is
    g(t) = b + conv(t, L) + conv(relu(conv(t, n) - c), V),
all kernels 3 x 3 places, so windows overlap in the image; places outside the image count as zero. Folds read t, and no fold changes t, so all folds
commute. t is read from M directions of the channels of its own place (normal): there, the image depends on the t of that place alone, along a straight line.
All shifts V are exactly perpendicular to these directions, so the block can be undone.

Encoding, fitting and the reasons for both are those of fold_block.py; every place of every image counts as a point.
"""
import torch
import torch.nn.functional as nn

from fold_block import dev, root

f64 = torch.float64


class ConvBlock:
    def __init__(self, stride=4, numbers=4, size=32, colours=3, seed=0):
        self.p, self.M, self.G, self.C, self.size, self.colours = stride, numbers, size // stride, colours * stride ** 2, size, colours; self.g = torch.Generator(device=dev).manual_seed(seed)
        self.N, self.c = torch.zeros(0, numbers, 3, 3, device=dev), torch.zeros(0, device=dev)

    def places(self, X):
        """images as rows of pixels -> maps (n, C, G, G)"""
        G, p = self.G, self.p; return X.reshape(-1, self.colours, G, p, G, p).permute(0, 1, 3, 5, 2, 4).reshape(-1, self.C, G, G)

    def pixels(self, P):
        G, p = self.G, self.p; return P.reshape(-1, self.colours, p, p, G, G).permute(0, 1, 4, 2, 5, 3).reshape(-1, self.colours * self.size ** 2)

    # ---------------------------------------------------------------- the block
    def folds(self, t):
        s = nn.conv2d(t, self.N, padding=1) - self.c[:, None, None]; on = (s > 0).to(t.dtype); return s * on, on

    def decode(self, t):
        """g(t), and which folds are on at which place"""
        y = self.b[:, None, None] + nn.conv2d(t, self.L, padding=1)
        if not len(self.c):
            return y, None
        h, on = self.folds(t); return y + nn.conv2d(h, self.V, padding=1), on

    def back(self, r, on):
        """r projected onto the slopes of the sheet: the block run backwards"""
        q = nn.conv_transpose2d(r, self.L, padding=1); return q if on is None else q + nn.conv_transpose2d(nn.conv_transpose2d(r, self.V, padding=1) * on, self.N, padding=1)

    def slope(self, p, on):
        y = nn.conv2d(p, self.L, padding=1); return y if on is None else y + nn.conv2d(nn.conv2d(p, self.N, padding=1) * on, self.V, padding=1)

    def coordinates(self, x):
        """t as read from the channels of its own place; exact on the sheet"""
        return torch.einsum("ncab,cm->nmab", x - self.b[:, None, None], self.read)

    def encode(self, X, outer=1, inner=2, chunk=1000):
        """the nearest position on the sheet for the whole map at once, as fold_block.Block.encode"""
        out, dot, pre = [], lambda a, b: (a * b).sum((1, 2, 3), keepdim=True), lambda r: torch.einsum("nmab,mk->nkab", r, self.P)
        for x in X.split(chunk):
            t = self.coordinates(x)
            for _ in range(outer):
                y, on = self.decode(t); r = self.back(x - y, on); dt = torch.zeros_like(t); z = pre(r); p, rz = z, dot(r, z)
                for _ in range(inner):
                    q = self.back(self.slope(p, on), on); a = rz / dot(p, q).clamp(min=1e-20); dt, r = dt + a * p, r - a * q; z = pre(r); new = dot(r, z); p, rz = z + new / rz.clamp(min=1e-20) * p, new
                t = t + dt
            out.append(t)
        return torch.cat(out)

    def error(self, X, chunk=1000, **k):
        """squared error after encoding and decoding, over the squared images (relative to the mean image)"""
        return float(sum(((x - self.decode(self.encode(x, **k))[0]) ** 2).double().sum() for x in X.split(chunk)) / (X ** 2).double().sum())

    def unfold(self, x):
        return x - nn.conv2d(self.folds(self.coordinates(x))[0], self.V, padding=1)

    def fold(self, x):
        return x + nn.conv2d(self.folds(self.coordinates(x))[0], self.V, padding=1)

    # ---------------------------------------------------------------- the regressions
    def features(self, t):
        """one row per place: 1, and t and all folds of the 3 x 3 places around"""
        a = t if not len(self.c) else torch.cat([t, self.folds(t)[0]], 1); n, q, G, _ = a.shape; a = nn.pad(a, (1, 1, 1, 1)); w = torch.cat([a[:, :, i:i + G, j:j + G] for i in range(3) for j in range(3)], 1).permute(0, 2, 3, 1).reshape(n * G * G, 9 * q)
        return torch.cat([torch.ones(len(w), 1, device=dev), w], 1)

    def rows(self, x):
        return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])

    def fit(self, X, T, ridge=1e-6, chunk=250):
        """shifts, straight-line part and the directions read, given positions and creases"""
        M, C, k = self.M, self.C, len(self.c); G = R = A = 0; I = torch.eye(C, device=dev, dtype=f64)
        for x, t in zip(X.split(chunk), T.split(chunk)):
            Z, y = self.features(t), self.rows(x); G, R = G + (Z.T @ Z).double(), R + (Z.T @ y).double(); a = torch.cat([torch.ones(len(y), 1, device=dev), self.rows(t), y], 1); A = A + (a.T @ a).double()
        W = torch.cholesky_solve(R, root(G, ridge)); q = M + 1; F = torch.linalg.solve(A[:q, :q], A[:q, q:]); S = A[q:, q:] - A[q:, :q] @ F                                    # each place from its own t along a straight line, and what that leaves
        Q = torch.linalg.qr(torch.linalg.solve(S + 1e-5 * torch.trace(S) / C * I, F[1:].T))[0]; W = W - W @ Q @ Q.T; own = 1 + 4 * (M + k); W[0] += F[0] @ Q @ Q.T; W[own:own + M] += F[1:] @ Q @ Q.T
        self.normal, self.b = Q.float(), W[0].float(); w = W[1:].reshape(3, 3, M + k, C).permute(3, 2, 0, 1).float().contiguous(); self.L, self.V = w[:, :M].contiguous(), w[:, M:].contiguous(); self.read = (Q @ torch.linalg.inv(F[1:] @ Q)).float()
        t = T[:1000]; on = self.folds(t)[1] if k else None; z = torch.randn(t.shape, generator=self.g, device=dev); H = self.rows(z).T.double() @ self.rows(self.back(self.slope(z, on), on)).double() / (len(z) * self.G ** 2); H = (H + H.T) / 2
        self.P = torch.linalg.inv(H + 1e-6 * torch.trace(H) * torch.eye(M, device=dev, dtype=f64)).float()                                                          # average system of a place, from random probes

    def start(self, T, k):
        """k creases in random directions of the 3 x 3 kernel, each through the t around a random place"""
        n = torch.randn(k, self.M, 3, 3, generator=self.g, device=dev); self.N = n / n.flatten(1).norm(dim=1)[:, None, None, None]; t = nn.pad(T[torch.randint(len(T), (k,), generator=self.g, device=dev)], (1, 1, 1, 1)); a = torch.randint(self.G, (2, k), generator=self.g, device=dev)
        self.c = torch.stack([(t[i, :, u:u + 3, v:v + 3] * self.N[i]).sum() for i, (u, v) in enumerate(a.T.tolist())])

    def turn(self, X, T, solves=5, chunk=250):
        """all creases by one regression, as fold_block.Block.turn"""
        k, M = len(self.c), self.M; y0, on = self.decode(T); E = X - y0; del y0; G = 0
        for t in T.split(chunk):
            Z = self.features(t); G = G + (Z.T @ Z).double()
        Rt = root(G, 1e-6)
        def free(e):                                                                                   # what the features cannot explain
            b = sum(self.features(t).T @ self.rows(a) for t, a in zip(T.split(chunk), e.split(chunk))); w = torch.cholesky_solve(b.double(), Rt).float()[1:].reshape(3, 3, M + k, self.C).permute(3, 2, 0, 1).contiguous(); w0 = torch.cholesky_solve(b.double(), Rt).float()[0]
            return e - w0[:, None, None] - nn.conv2d(torch.cat([T, self.folds(T)[0]], 1), w, padding=1)
        u = nn.pad(T, (1, 1, 1, 1)); g = self.G; u = torch.cat([u[:, :, i:i + g, j:j + g] for i in range(3) for j in range(3)] + [-torch.ones_like(T[:, :1])], 1); D = u.shape[1]; v2 = (self.V ** 2).sum((0, 2, 3)); ur, o = self.rows(u), self.rows(on)
        prior = float((E ** 2).mean()); back = lambda e: (self.rows(nn.conv_transpose2d(free(e), self.V, padding=1)) * o).T @ ur
        H = sum(a.T @ (b[:, :, None] * b[:, None, :]).reshape(len(b), -1) for a, b in zip(o.split(20000), ur.split(20000))).reshape(k, D, D) * v2[:, None, None]; low = torch.full((D,), 1e-6 * len(ur) * float(v2.mean()) + 1e-20, device=dev); low[-1] = prior + 1e-20
        Mi = torch.linalg.inv((H + torch.diag_embed(1e-5 * H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True) + low)).double()).float(); pre = lambda r: (Mi @ r[:, :, None])[..., 0]
        def apply(y):
            z = back(nn.conv2d(torch.einsum("ndab,kd->nkab", u, y) * on, self.V, padding=1)); z[:, -1] += prior * y[:, -1]; return z
        r = back(E); r[:, -1] -= prior * self.c; y = torch.zeros_like(r); z = pre(r); p, rz = z, (r * z).sum()
        for _ in range(solves):
            q = apply(p); a = (p * q).sum()
            if not a > 0:
                break
            a = rz / a; y, r = y + a * p, r - a * q; z = pre(r); new = (r * z).sum(); p, rz = z + new / rz * p, new
        N = self.N + y[:, :-1].reshape(k, 3, 3, M).permute(0, 3, 1, 2); l = N.flatten(1).norm(dim=1).clamp(min=1e-20); self.N, self.c = (N / l[:, None, None, None]).contiguous(), (self.c + y[:, -1]) / l

    def whiten(self, T):
        """the M numbers of a place back to mean 0 and covariance 1, the block carried along"""
        q = self.rows(T).double(); m = q.mean(0); K = torch.linalg.cholesky(torch.cov(q.T) + 1e-12 * torch.eye(self.M, device=dev, dtype=f64)); T = torch.einsum("nmab,km->nkab", T - m.float()[:, None, None], torch.linalg.inv(K).float()); m, K = m.float(), K.float()
        if hasattr(self, "L"):
            self.b = self.b + torch.einsum("cmab,m->c", self.L, m); self.L = torch.einsum("cmab,mk->ckab", self.L, K).contiguous()
        if len(self.c):
            N = torch.einsum("jmab,mk->jkab", self.N, K); l = N.flatten(1).norm(dim=1); self.c = (self.c - torch.einsum("jmab,m->j", self.N, m)) / l; self.N = (N / l[:, None, None, None]).contiguous(); self.V = (self.V * l[None, :, None, None]).contiguous()
        return T


def fit_conv_block(X, folds, stride=4, numbers=4, size=32, colours=3, rounds=60, flat=10, images=10000, seed=0, report=None):
    """X: images as rows of pixels, relative to their mean image. A flat sheet settles, then all folds are added. A round: place a new sample of
    images on the sheet, turn all creases (on a fifth of the sample), regress the sheet on the positions. The last round uses all images."""
    B = ConvBlock(stride, numbers, size, colours, seed); X = B.places(X); some = lambda: X[torch.randperm(len(X), generator=B.g, device=dev)[:images]]
    x = some(); R = torch.linalg.qr(torch.randn(B.C, numbers, generator=B.g, device=dev))[0]; T = B.whiten(torch.einsum("ncab,cm->nmab", x, R)); B.fit(x, T)
    for _ in range(flat):
        x = some(); T = B.whiten(B.encode(x)); B.fit(x, T)
    if report:
        report(0, B)
    if folds:
        B.start(T, folds); B.fit(x, T)
        for i in range(1, rounds + 1):
            x = some() if i < rounds else X; T = B.whiten(B.encode(x)); B.turn(x[:images // 5], T[:images // 5]); B.fit(x, T)
            if report:
                report(i, B)
    return B
