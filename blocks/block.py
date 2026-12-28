"""One strict block of parallel folds, dense or convolutional, built forward by regressions, on the GPU.

The block is a folded sheet. The sheet coordinates t, M channels at every spatial location, give the image
    g(t) = b + t L + phi(t N - c) V.
Every matrix acts as given in maps.py: as a matrix (dense), or as a convolution over locations. t L carries the sheet coordinates into the image (the skip path), the folds are
added to it. t is read from M directions of the patch at its own location (normal): there the image depends on t alone, along a straight line. All
shifts V are exactly perpendicular to these directions. So no fold changes t, all folds commute, and undoing them is subtracting them.

encode   the nearest position on the sheet: what g(t) leaves of the image goes back through the folds. Nothing in it is fitted.
fit      a round: encode a sample of images, turn all creases by one regression, regress the images on the sheet coordinates and hinges. No gradients through the network.
The forward construction uses the piecewise-linear ReLU profile.
"""

import torch

from training.paired import paired_axes

from .bends import ACTIVATIONS

dev = "cuda" if torch.cuda.is_available() else "cpu"
f64 = torch.float64
DEFAULT_CG_STEPS = 1
DEFAULT_PASSES = 2 + 2 * DEFAULT_CG_STEPS  # one correction of the initial coordinates
eye = lambda n: torch.eye(n, dtype=f64, device=dev)


def gram(A, B, chunk=2500):
    """A' B in single precision, summed over chunks of rows in double"""
    return sum(
        (A[i : i + chunk].T @ B[i : i + chunk]).double()
        for i in range(0, len(A), chunk)
    )


def root(G, ridge):
    """Cholesky factor of G with a ridge, in units of its mean diagonal; ten times more ridge until it exists"""
    while True:
        L, bad = torch.linalg.cholesky_ex(
            G + ridge * torch.trace(G) / len(G) * eye(len(G))
        )
        if not bad:
            return L
        ridge *= 10


def descend(apply, r, steps, pre=lambda r: r, dot=None):
    """`steps` conjugate-gradient steps from 0 towards apply(y) = r, by default for every row (or map) on its own"""
    dot = dot or (
        lambda a, b: (a * b).flatten(1).sum(1).reshape(-1, *[1] * (a.dim() - 1))
    )
    y = torch.zeros_like(r)
    z = pre(r)
    p, rz = z, dot(r, z)
    for _ in range(steps):
        q = apply(p)
        a = dot(p, q)
        a = torch.where(a > 0, rz / a.clamp(min=1e-30), torch.zeros_like(a))
        y, r = y + a * p, r - a * q
        z = pre(r)
        new = dot(r, z)
        p, rz = z + new / rz.clamp(min=1e-30) * p, new
    return y


class Block:
    paired_normal = None

    def __init__(
        self,
        maps,
        latent,
        seed=0,
        passes=DEFAULT_PASSES,
        cg_steps=DEFAULT_CG_STEPS,
        *,
        phi="relu",
    ):
        """maps: Dense or Conv from maps.py; latent: M, sheet coordinates per location; passes, cg_steps: of the encoder"""
        if phi not in ACTIVATIONS:
            raise ValueError(f"Unknown bend profile {phi}")
        self.phi = phi
        self.passes, self.cg_steps = passes, cg_steps
        self.maps, self.M, self.g = (
            maps,
            latent,
            torch.Generator(device=dev).manual_seed(seed),
        )
        self.N, self.c, self.V = (
            torch.zeros(maps.window, latent, 0, device=dev),
            torch.zeros(0, device=dev),
            torch.zeros(maps.window, 0, maps.patch_dim, device=dev),
        )

    @property
    def folds(self):
        return len(self.c)

    # ---------------------------------------------------------------- images in and out
    def split(self, X):
        """images, rows of pixels -> maps"""
        return self.maps.split(torch.as_tensor(X, device=dev, dtype=torch.float32))

    def join(self, x):
        return self.maps.join(x)

    # ---------------------------------------------------------------- the sheet
    def activations(self, t):
        """Feature values and slopes, the latter an active-set indicator for ReLU."""
        s = self.maps.apply(t, self.N) - self.maps.shape(self.c)
        return ACTIVATIONS[self.phi](s)

    def decode(self, t):
        """g(t) as a map, and the slopes of the bend profiles"""
        h, on = self.activations(t)
        return self.maps.shape(self.b) + self.maps.apply(t, self.L) + self.maps.apply(
            h, self.V
        ), on

    def slope(self, p, on):
        """how g changes when t changes by p, at the slopes given by `on`"""
        return self.maps.apply(p, self.L) + self.maps.apply(
            self.maps.apply(p, self.N) * on, self.V
        )

    def back(self, r, on):
        """the transpose of slope: the block run backwards"""
        return self.maps.adjoint(r, self.L) + self.maps.adjoint(
            self.maps.adjoint(r, self.V) * on, self.N
        )

    def coordinates(self, x):
        """t as read from its own location; exact on the sheet"""
        return self.maps.mix(x - self.maps.shape(self.b), self.read)

    def unfold(self, x):
        return x - self.maps.apply(self.activations(self.coordinates(x))[0], self.V)

    def fold(self, x):
        return x + self.maps.apply(self.activations(self.coordinates(x))[0], self.V)

    # ---------------------------------------------------------------- the encoder
    def encode(self, X, passes=None, cg_steps=None):
        """The nearest position on the sheet, for maps X. Starts at t as read from the image. Then what is left goes back through the folds, and the system of the piece t
        is on is solved by `cg_steps` conjugate-gradient steps, each one pass there and one back; in the units of the sheet coordinates its average is the identity. This costs
        2 + 2 cg_steps passes and is repeated until `passes` are used up."""
        out = []
        for x in X.split(max(1, 64000 // self.maps.locations)):
            t = self.coordinates(x)
            for cg in self.schedule(passes, cg_steps):
                y, on = self.decode(t)
                t = t + descend(
                    lambda p, on=on: self.back(self.slope(p, on), on),
                    self.back(x - y, on),
                    cg,
                )
            out.append(t)
        return torch.cat(out)

    def schedule(self, passes=None, cg_steps=None):
        """solver steps for every return to the image"""
        passes, cg = passes or self.passes, cg_steps or self.cg_steps
        assert passes % (2 + 2 * cg) == 0, f"passes must be a multiple of {2 + 2 * cg}"
        return [cg] * (passes // (2 + 2 * cg))

    def reading(self, x, m, noise):
        """For noisy or incomplete images (noise: variance per pixel; m: 1 or 0, the known pixels): the best linear reading of the sheet coordinates from the known pixels of each patch: the sheet taken as flat, bends and noise as independent errors, sheet coordinates with the covariance they have at a location"""
        x = self.maps.rows(x) - self.middle
        w = 1 / (self.rest + self.rest.mean() + noise)
        F, one = self.line, torch.linalg.inv(self.spread).float()
        if isinstance(m, float):
            return self.maps.unrows(
                torch.linalg.solve((w * F) @ F.T + one, (x * w @ F.T).T).T
            )
        w = w * self.maps.rows(m)
        return self.maps.unrows(
            torch.cat(
                [
                    torch.linalg.solve(
                        (v[:, None, :] * F) @ F.T + one, ((a * v) @ F.T)[:, :, None]
                    )[..., 0]
                    for v, a in zip(w.split(500), x.split(500))
                ]
            )
        )

    def error(self, X, chunk=1000, **k):
        """share of the variance of the images X that is lost by encoding and decoding them"""
        x = self.split(X)
        return float(
            sum(
                ((a - self.decode(self.encode(a, **k))[0]) ** 2).double().sum()
                for a in x.split(chunk)
            )
            / ((x - x.mean(0)) ** 2).double().sum()
        )

    # ---------------------------------------------------------------- the regressions; every location of every image is a point
    def features(self, t):
        """one row per location: 1, then t and all hinges of every location in the window"""
        w = self.maps.around(torch.cat([t, self.activations(t)[0]], 1))
        return torch.cat([torch.ones(len(w), 1, device=dev), w], 1)

    def chunks(self, *a):
        n = max(1, 10000 // self.maps.locations)
        return zip(*[q.split(n) for q in a])

    def regression_normal(self, S, F):
        """Keep the paired subspace, or use the least disturbed linear readings."""
        if self.paired_normal is not None:
            return self.paired_normal.double()
        ridge = 1e-5 * S.trace() / len(S)
        return torch.linalg.qr(torch.linalg.solve(S + ridge * eye(len(S)), F[1:].T))[0]

    def coefficients(self, G, R, W, F, T, energy, ridge):
        return W

    def fit(self, X, T, ridge=1e-6):
        """The sheet for given sheet coordinates and creases: all points regressed on t and all hinges. The directions t is read from are those that follow the t of the same
        location along a straight line, least disturbed by everything else. Everything but this line is kept out of them."""
        M, C = self.M, self.maps.patch_dim
        q = M + 1
        G = R = A = 0
        for x, t in self.chunks(X, T):
            Z, y = self.features(t), self.maps.rows(x)
            G, R = G + gram(Z, Z), R + gram(Z, y)
            a = torch.cat([torch.ones(len(y), 1, device=dev), self.maps.rows(t), y], 1)
            A = A + gram(a, a)
        W = torch.cholesky_solve(R, root(G, ridge))
        F = torch.linalg.solve(A[:q, :q], A[:q, q:])
        S = (A[q:, q:] - A[q:, :q] @ F) / A[
            0, 0
        ]  # F: the line; S: covariance of what it leaves
        Q = self.regression_normal(S, F)
        W = self.coefficients(G, R, W, F, T, A[q:, q:].trace(), ridge)
        W = W - W @ Q @ Q.T
        own = 1 + self.maps.window // 2 * (M + self.folds)
        W[0] += F[0] @ Q @ Q.T
        W[own : own + M] += F[1:] @ Q @ Q.T
        w = W[1:].reshape(self.maps.window, M + self.folds, C).float()
        self.b, self.L, self.V = W[0].float(), w[:, :M], w[:, M:]
        self.normal, self.read, self.middle, self.line, self.rest = (
            Q.float(),
            (Q @ torch.linalg.inv(F[1:] @ Q)).float(),
            F[0].float(),
            F[1:].float(),
            S.diagonal().float(),
        )
        t = T[: max(1000, 25000 // self.maps.locations)]
        y, _ = self.decode(t)
        self.left = float(((X[: len(t)] - y) ** 2).mean())
        return self.measure(T)

    def add_folds(self, T, k):
        """k folds with creases in random directions, each through the t around a random location"""
        n = torch.randn(k, self.maps.window * self.M, generator=self.g, device=dev)
        n = n / n.norm(dim=1, keepdim=True)
        u = self.maps.around(
            T[torch.randperm(len(T), generator=self.g, device=dev)[:5000]]
        )
        self.c = (u[torch.randint(len(u), (k,), generator=self.g, device=dev)] * n).sum(
            1
        )
        self.N = n.T.reshape(self.maps.window, self.M, k)
        self.V = torch.zeros(self.maps.window, k, self.maps.patch_dim, device=dev)

    def turn(self, X, T, solves=5):
        """All creases by one regression. With local slopes fixed, changes dn_j, dc_j move the points relative to the creases by m_j = t . dn_j - dc_j and the image by
        (m times the local slope) V, linear in all of them together. What the block leaves is regressed on this, with the shifts free to follow. Offsets have a
        prior around the middle, with the weight of one observation: it brings creases back that have left the data."""
        k, M, maps = self.folds, self.M, self.maps
        y, on = self.decode(T)
        E = X - y
        Rt = root(
            sum(gram(Z, Z) for (t,) in self.chunks(T) for Z in [self.features(t)]), 1e-6
        )
        h = torch.cat([T, self.activations(T)[0]], 1)

        def free(e):
            """what t and the hinges cannot explain"""
            b = torch.cat(
                [
                    maps.rows(e).sum(0).double()[None],
                    maps.correlate(h, e).reshape(-1, maps.patch_dim),
                ]
            )
            w = torch.cholesky_solve(b, Rt).float()
            return (
                e
                - maps.shape(w[0])
                - maps.apply(h, w[1:].reshape(maps.window, M + k, maps.patch_dim))
            )

        u = maps.around(T)
        u = torch.cat([u, -torch.ones(len(u), 1, device=dev)], 1)
        D = u.shape[1]
        o = maps.rows(on)
        v2 = (self.V**2).sum((0, 2))
        prior = float((E**2).mean()) * len(T) / self.total
        H = (
            sum(
                a.T @ (b[:, :, None] * b[:, None, :]).reshape(len(b), -1)
                for a, b in zip(o.square().split(5000), u.split(5000))
            ).reshape(k, D, D)
            * v2[:, None, None]
        )
        low = torch.full((D,), 1e-6 * len(u) * float(v2.mean()) + 1e-20, device=dev)
        low[-1] = prior + 1e-20
        Hi = torch.linalg.inv(
            (
                H
                + torch.diag_embed(
                    1e-5 * H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True) + low
                )
            ).double()
        ).float()
        last = torch.zeros(D, device=dev)
        last[-1] = prior
        back = lambda e: (maps.rows(maps.adjoint(free(e), self.V)) * o).T @ u
        apply = lambda y: back(maps.apply(maps.unrows(u @ y.T) * on, self.V)) + last * y
        y = descend(
            apply,
            back(E) - last * self.creases(),
            solves,
            lambda r: (Hi @ r[:, :, None])[..., 0],
            lambda a, b: (a * b).sum(),
        )
        self.set_creases(self.creases() + y)

    def creases(self):
        """(k, window M + 1): normals and offsets in one row per fold"""
        return torch.cat([self.N.reshape(-1, self.folds).T, self.c[:, None]], 1)

    def set_creases(self, a):
        if self.phi != "relu":
            # Changing preactivation scale would change the function.
            self.c = a[:, -1]
            self.N = a[:, :-1].T.reshape(self.maps.window, self.M, -1)
            return torch.ones_like(self.c)
        l = a[:, :-1].norm(dim=1).clamp(min=1e-20)
        self.c = a[:, -1] / l
        self.N = (a[:, :-1] / l[:, None]).T.reshape(self.maps.window, self.M, -1)
        return l

    def measure(self, T):
        """Origin and units of the sheet coordinates, the sheet carried along: 0 is the mean of the sheet coordinates T, and a step of length 1 moves the image by 1, on average over images and
        directions. The average of J J' (J: slope of the sheet) is then the identity, estimated from random probes. Returns m, A: the new sheet coordinates are (t - m) A."""
        q = self.maps.rows(T).double()
        m, C = q.mean(0), torch.cov(q.T)
        t = T[: max(1000, 25000 // self.maps.locations)]
        on = self.activations(t)[1]
        z = torch.randn(t.shape, generator=self.g, device=dev)
        z = z if self.maps.locations > 1 else torch.linalg.qr(z)[0] * len(z) ** 0.5
        H = gram(
            self.maps.rows(z), self.maps.rows(self.back(self.slope(z, on), on))
        ) / (len(z) * self.maps.locations)
        A = torch.linalg.cholesky((H + H.T) / 2)
        self.spread = A.T @ C @ A
        Ai, A, m = torch.linalg.inv(A).float(), A.float(), m.float()
        self.b, self.L = self.b + (m @ self.L).sum(0), Ai @ self.L
        self.middle, self.line = self.middle + m @ self.line, Ai @ self.line
        self.read = self.read @ A
        if self.folds:
            a = torch.cat(
                [
                    (Ai @ self.N).reshape(-1, self.folds).T,
                    (self.c - (m @ self.N).sum(0))[:, None],
                ],
                1,
            )
            self.V = self.V * self.set_creases(a)[None, :, None]
        return m, A

    # ---------------------------------------------------------------- saving
    def state(self):
        return {"phi": self.phi} | {
            n: getattr(self, n)
            for n in (
                "N",
                "c",
                "b",
                "L",
                "V",
                "normal",
                "read",
                "middle",
                "line",
                "rest",
                "left",
                "spread",
            )
        }

    def load(self, state):
        for n, v in state.items():
            setattr(self, n, v.to(dev) if torch.is_tensor(v) else v)
        return self


def fit_block(
    X,
    maps,
    latent,
    folds,
    rounds=160,
    points=640000,
    seed=0,
    passes=DEFAULT_PASSES,
    cg_steps=DEFAULT_CG_STEPS,
    report=None,
    *,
    pairs=None,
    strength=1.0,
    phi="relu",
):
    """A block fitted to the images X (rows of pixels). The sheet starts flat, along random directions, and settles for a round; then all folds are added. rounds: the search budget. points: locations of images per round, as far as there are; the creases are turned on a
    fifth of them, or on half of the images if there are few. The last round uses all images.
    report(round, block) is called after every round, and once before the folds are added (round 0).
    Optional pairs=(first,second) select the normal subspace once using paired_axes. strength=0 with pairs fixes PCA axes."""
    B = Block(maps, latent, seed, passes, cg_steps, phi=phi)
    X = torch.as_tensor(X, device=dev, dtype=torch.float32)
    X = B.split(X)
    n = B.total = len(X)
    sample, turned = (
        min(n, points // maps.locations),
        min(n // 2, points // 5 // maps.locations),
    )
    some = lambda: (
        X if sample == n else X[torch.randperm(n, generator=B.g, device=dev)[:sample]]
    )

    def pick(x, T):
        i = torch.randint(len(x), (turned,), generator=B.g, device=dev)
        return x[i], T[i]

    x = some()
    start = torch.linalg.qr(
        torch.randn(maps.patch_dim, latent, generator=B.g, device=dev)
    )[0]
    if pairs is not None:
        a, b = pairs
        B.paired_normal, _, _ = paired_axes(B.split(a), B.split(b), latent, strength)
        start = B.paired_normal
    B.fit(x, maps.mix(x, start))
    B.fit(x, B.encode(x))
    if report:
        report(0, B)
    T = B.encode(x)
    B.add_folds(T, folds)
    B.fit(x, T)
    for i in range(1, rounds + 1):
        x = some() if i < rounds else X
        T = B.encode(x)
        B.turn(*pick(x, T))
        B.fit(x, T)
        if report:
            report(i, B)
    return B
