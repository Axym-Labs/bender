"""One strict block of parallel folds, built forward by regressions, on the GPU.

The block is a folded sheet. A position t on it (d coordinates) is the point
    g(t) = b + t L + sum_j v_j relu(n_j . t - c_j).
The straight-line part inside the normal subspace depends on t alone, and every shift v_j is exactly
perpendicular to that subspace, so the folds are parallel: they commute, and undoing them is subtracting them
(Block.fold, Block.unfold).

A point is encoded as the nearest position on the sheet (Block.encode) and decoded with g. Noisy or incomplete points are
encoded the same way, given the noise level and what is known; decoding them denoises them or fills them in. What is dropped is what
is perpendicular to the sheet; without folds this is PCA. All parameters are the block's; the encoder has none.

Fitting (fit_block) alternates between placing the points on the sheet and regressing the block on their positions:
    shifts and straight-line part   given the creases                                       Block.fit
    normal subspace                 the directions that follow t most nearly straight       Block.fit
    creases                         all together, given the side each point is on           Block.turn
All folds start at once, in random directions through random points (Block.start). Nothing is searched, and
nothing is trained by gradients. Details: method_details.md in the internal repository.
"""
import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
f64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)
eye = lambda n: torch.eye(n, dtype=torch.float64, device=dev)


def gram(A, B, chunk=2500):
    """A' B in single precision, summed over chunks of points in double"""
    return sum((A[i:i + chunk].T @ B[i:i + chunk]).double() for i in range(0, len(A), chunk))


def root(G, ridge):
    """Cholesky factor of G with a ridge, in units of its mean diagonal; ten times more ridge until it exists"""
    while True:
        L, bad = torch.linalg.cholesky_ex(G + ridge * torch.trace(G) / len(G) * eye(len(G)))
        if not bad:
            return L
        ridge *= 10


def centred(X):
    """points in single precision around their mean, the mean, the covariance"""
    X = f64(X); mu = X.mean(0); return (X - mu).float(), mu, torch.cov(X.T)


def spread(on):
    """for each fold the share of points past its crease, and for each pair the share past both"""
    return on.mean(0), on.T @ on / len(on)


class Block:
    """N (k, d), c (k,): creases N . t = c with unit normals; b (D,), L (d, D): straight-line part; V (k, D): shifts;
    normal (D, d): orthonormal basis of the normal subspace. Points are relative to mu."""
    def __init__(self, mu, d, seed=0):
        self.mu, self.d, self.g = mu, d, torch.Generator(device=dev).manual_seed(seed)

    # ---------------------------------------------------------------- the block

    def decode(self, t):
        """g(t), and which folds each position is past"""
        s = t @ self.N.T - self.c; on = (s > 0).float(); return self.b + t @ self.L + (s * on) @ self.V, on

    def back(self, r, on):
        """r projected onto the slopes of the piece each position is on: the block run backwards"""
        return r @ self.L.T + ((r @ self.V.T) * on) @ self.N

    def average_system(self, on):
        """mean over the points of J J', J the slopes of the piece a point is on"""
        one, both = spread(on); X = self.N.T @ (one[:, None] * self.V @ self.L.T); return self.N.T @ (both * (self.V @ self.V.T)) @ self.N + X + X.T + self.L @ self.L.T

    def coordinates(self, X):
        """the position whose point has the same normal coordinates as x: what the block's exact inverse reads"""
        A = self.L.double() @ self.normal.double(); return torch.linalg.solve(A.T, ((X - self.b) @ self.normal).double().T).T.float()

    def encode(self, X, noise=0.0, known=None, outer=1, inner=2):
        """The nearest position on the sheet, for points relative to mu. Starts at the normal coordinates, the linear reading that
        folds and noise disturb least. `outer` times, what is left of the point goes back through the folds, and the d x d
        system of the piece the position is on is solved by `inner` conjugate-gradient steps, each one pass there and one back,
        preconditioned with the average system of the block. Costs outer (2 + 2 inner) passes through the block.
        For points with noise of this variance in every coordinate, or of which only some coordinates are known (known: 1 or 0, same
        shape as X): the likeliest position, given that positions have spread 1. Only what is known goes back, and
        the start is the best linear reading from it."""
        out, plain = [], noise == 0 and known is None; s2 = 0.0 if plain else self.left + noise; P = self.P if plain else torch.linalg.inv(self.H * (1.0 if known is None else float(known.float().mean())) + s2 * eye(self.d)).float()
        for i in range(0, len(X), 5000):
            x, m = X[i:i + 5000], 1.0 if known is None else known[i:i + 5000].float(); t = self.coordinates(x) if plain else self.reading(x, m, noise)
            for _ in range(outer):
                y, on = self.decode(t); r = self.back((x - y) * m, on) - s2 * t; dt = torch.zeros_like(t); z = r @ P; p, rz = z, (r * z).sum(1, keepdim=True)
                for _ in range(inner):
                    q = self.back((p @ self.L + ((p @ self.N.T) * on) @ self.V) * m, on) + s2 * p; a = rz / (p * q).sum(1, keepdim=True).clamp(min=1e-20)
                    dt, r = dt + a * p, r - a * q; z = r @ P; new = (r * z).sum(1, keepdim=True); p, rz = z + new / rz.clamp(min=1e-20) * p, new
                t = t + dt
            out.append(t)
        return torch.cat(out)

    def reading(self, x, m, noise):
        """the best linear reading of positions with spread 1 from the known coordinates: the sheet taken as flat, bends and noise as
        independent errors of the coordinates; one d x d system per point if points differ in what is known"""
        w = m / (self.rest + self.rest.mean() + noise); F = self.slope; x = (x - self.middle) * w @ F.T; one = torch.eye(self.d, device=dev)
        return torch.linalg.solve((w * F) @ F.T + one, x.T).T if w.dim() == 1 else torch.cat([torch.linalg.solve((v[:, None, :] * F) @ F.T + one, a[:, :, None])[..., 0] for v, a in zip(w.split(500), x.split(500))])

    def error(self, X, **k):
        """share of the variance of the points X that is lost by encoding and decoding them"""
        X = (f64(X) - self.mu).float(); return float(sum(((x - self.decode(self.encode(x, **k))[0]) ** 2).double().sum() for x in X.split(10000)) / ((X - X.mean(0)) ** 2).double().sum())

    def unfold(self, X):
        """undo the folds: exact, the folds depend only on normal coordinates and move only the others"""
        return X - torch.relu(self.coordinates(X) @ self.N.T - self.c) @ self.V

    def fold(self, X):
        """the inverse of unfold"""
        return X + torch.relu(self.coordinates(X) @ self.N.T - self.c) @ self.V

    def ambient(self):
        """creases n . x = c in the coordinates of the data"""
        A = torch.linalg.inv(self.L.double() @ self.normal.double()); n = self.N.double() @ A.T @ self.normal.double().T; return n, self.c.double() + n @ (self.mu + self.b.double())

    # ---------------------------------------------------------------- the regressions

    def features(self, T):
        return torch.cat([torch.ones(len(T), 1, device=dev), T, torch.relu(T @ self.N.T - self.c)], 1)

    def fit(self, X, T, ridge=1e-6, chunk=10000):
        """The block for given positions T and creases. First all points are regressed on t and all hinges. The normal subspace is
        then the d directions that follow t along straight lines, least disturbed by hinges and by what is left over. The
        hinges are kept outside it only, where they are shifts."""
        d = self.d; G = R = 0; e = d + 1
        for i in range(0, len(X), chunk):
            Z = self.features(T[i:i + chunk]); G, R = G + gram(Z, Z), R + gram(Z, X[i:i + chunk])
        W = torch.cholesky_solve(R, root(G, ridge)); F = torch.linalg.solve(G[:e, :e], torch.cat([G[:e, e:], R[:e]], 1)); k = G.shape[1] - e; bend = G[e:, e:] - G[e:, :e] @ F[:, :k]; V = W[e:]
        left = sum(gram(x - z, x - z) for x, z in ((X[i:i + chunk], self.features(T[i:i + chunk]) @ W.float()) for i in range(0, len(X), chunk)))
        S = (V.T @ bend @ V + left) / len(X); Q = torch.linalg.qr(torch.linalg.solve(S + 1e-5 * torch.trace(S) / len(S) * eye(len(S)), F[1:, k:].T))[0]
        self.middle, self.slope, self.rest, self.left = F[0, k:].float(), F[1:, k:].float(), S.diagonal().float(), float(torch.trace(left)) / len(X) / len(left)
        W = W - W @ Q @ Q.T; W[:e] += torch.linalg.solve(G[:e, :e], R[:e] @ Q) @ Q.T; self.normal, W = Q.float(), W.float(); self.b, self.L, self.V = W[0], W[1:e], W[e:]
        on = (T[:25000] @ self.N.T > self.c).float(); self.H = self.average_system(on).double(); self.P = torch.linalg.inv(self.H + 1e-9 * torch.trace(self.H) * eye(d)).float()

    def start(self, T, k):
        """k creases in random directions, each through the position of a random point"""
        n = torch.randn(k, self.d, generator=self.g, device=dev); self.N = n / n.norm(dim=1, keepdim=True); self.c = (T[torch.randint(len(T), (k,), generator=self.g, device=dev)] * self.N).sum(1)

    def turn(self, X, T, points=25000, solves=5):
        """All creases by one regression. With the sides fixed, changes dn_j, dc_j move the points relative to the creases by
        m_j = t . dn_j - dc_j and the block by sum_j (m_j on the far side of crease j) v_j, linear in all of them together. What the
        block leaves is regressed on this, with the shifts free to follow.
        Offsets have a prior around the middle of the data, with the weight of one observation: it brings creases back that
        have left the data. Solved roughly by `solves` conjugate-gradient steps on a sample of the points."""
        ix = torch.randint(len(X), (points,), generator=self.g, device=dev) if points < len(X) else slice(None); t, x = T[ix], X[ix]; n, k, d = len(x), len(self.c), self.d
        Z = self.features(t); V = self.V; E = x - Z @ torch.cat([self.b[None], self.L, V]); P = torch.cat([t, -Z[:, :1]], 1); on = (Z[:, d + 1:] > 0).float(); s2 = (V ** 2).sum(1)
        Q = Z @ torch.linalg.solve_triangular(root(gram(Z, Z), 1e-5), eye(k + d + 1), upper=False).T.float(); free = lambda U: U - Q @ (Q.T @ U)                  # what the features cannot explain
        prior = float((E ** 2).sum()) / n / X.shape[1] * n / len(X)
        H = sum(on[i:i + 5000].T @ (P[i:i + 5000, :, None] * P[i:i + 5000, None, :]).reshape(-1, (d + 1) ** 2) for i in range(0, n, 5000)).reshape(k, d + 1, d + 1) * s2[:, None, None]
        low = torch.cat([torch.full((d,), 1e-6 * n * float(s2.mean()) + 1e-20, device=dev), torch.full((1,), prior + 1e-20, device=dev)]); M = torch.linalg.inv((H + torch.diag_embed(1e-5 * H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True) + low)).double()).float()
        def apply(y):
            m = P @ y.T; o = (((free((m * on) @ V)) @ V.T) * on).T @ P; o[:, d] += prior * y[:, d]; return o
        pre = lambda r: (M @ r[:, :, None])[..., 0]; r = ((free(E) @ V.T) * on).T @ P; r[:, d] -= prior * self.c; y = torch.zeros_like(r); z = pre(r); p, rz = z, (r * z).sum()
        for _ in range(solves):
            q = apply(p); a = (p * q).sum()
            if not a > 0:                                                               # rounding has used up the directions
                break
            a = rz / a; y, r = y + a * p, r - a * q; z = pre(r); new = (r * z).sum(); p, rz = z + new / rz * p, new
        N = self.N + y[:, :d]; l = N.norm(dim=1).clamp(min=1e-20); self.N, self.c = N / l[:, None], (self.c + y[:, d]) / l

    def whiten(self, T):
        """positions back to mean 0 and covariance 1, the block carried along"""
        m = T.mean(0); L = torch.linalg.cholesky(torch.cov(T.T.double()) + 1e-12 * eye(self.d)).float(); N = self.N @ L; l = N.norm(dim=1); self.c = (self.c - self.N @ m) / l; self.N = N / l[:, None]
        self.b, self.L = self.b + m @ self.L, L.T @ self.L; self.V = self.V * l[:, None]; return torch.linalg.solve_triangular(L, (T - m).T, upper=False).T


def fit_block(X, folds, d, rounds=160, seed=0, report=None):
    """A block of `folds` folds on a sheet of d dimensions, fitted to the points X. The sheet starts flat, along d random
    directions, and settles for three rounds without folds (towards the plane of PCA); then all folds are added. A round: place the points on the sheet, turn all creases, regress the sheet on the positions.
    rounds: the search budget. report(round, block) is called after every round."""
    X, mu, C = centred(X); B = Block(mu, d, seed); R = torch.linalg.qr(torch.randn(len(C), d, generator=B.g, device=dev, dtype=torch.float64))[0]
    T = X @ (R @ torch.linalg.inv(torch.linalg.cholesky(R.T @ C @ R)).T).float(); B.N, B.c = torch.zeros(0, d, device=dev), torch.zeros(0, device=dev); B.fit(X, T)
    for _ in range(3):
        T = B.whiten(B.encode(X)); B.fit(X, T)
    B.start(T, folds); B.fit(X, T)
    for i in range(1, rounds + 1):
        T = B.whiten(B.encode(X)); B.turn(X, T); B.fit(X, T)
        if report:
            report(i, B)
    return B


def pca_error(X, Xt, d):
    """share of the variance of Xt that PCA with d components, fitted to X, loses"""
    X, mu, C = centred(X); U = torch.linalg.eigh(C)[1][:, -d:]; x = f64(Xt) - mu; return float(((x - x @ U @ U.T) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
