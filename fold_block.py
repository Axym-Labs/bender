"""One strict block of parallel folds, built forward by regressions, on the GPU.

All normals lie in the normal subspace (d dimensions), all shifts in the shift subspace, orthogonal to
it, so n_j . v_i = 0 for every pair and the normal coordinates never move. The block is
    shift coordinates = b + L normal coordinates + sum_j v_j relu(n_j . normal coordinates - c_j).

The block is piecewise linear, and every part of it is the answer to a linear regression:
    shifts                 given the creases                                                Block.fit
    creases and subspaces  together, given which side of every crease each point is on      Block.turn
Both are repeated: the regression moves the creases and turns the subspaces, some points change sides, and so
on. All folds of the block start at once, roughly placed from the third moments of the data (Block.starts).
PCA's choice, the top d principal directions for the normals, is only where the subspaces start; without folds
they stay there. The search budget is the number of steps. Details: method_details.md in the internal repository.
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


class Block:
    """The two subspaces of a strict block. N (k, d), c (k,): the creases N . t = c, with unit normals, in the
    whitened normal coordinates t = (x - mu) @ into. Only the points themselves are held for all points; hinge
    values are made in chunks, or for a random sample of the points."""
    def __init__(self, data, d, normal=None, points=12500, seed=0):
        """data: from centred(). normal: basis (D x d) of the normal subspace; None: PCA's top d directions.
        points: size of the random samples of points on which creases and subspaces are regressed."""
        self.data, self.d, self.points = data, d, points; self.X, self.mu, self.C = data; self.g = torch.Generator(device=dev).manual_seed(seed)
        Bn = torch.linalg.eigh(self.C)[1][:, -d:] if normal is None else torch.linalg.qr(normal)[0]
        lam, U = torch.linalg.eigh(Bn.T @ self.C @ Bn); self.Vt, self.sd = Bn @ U, lam.sqrt(); self.into = self.Vt / self.sd; self.T = self.X @ self.into.float()

    def features(self, T):
        return torch.cat([torch.ones(len(T), 1, dtype=T.dtype, device=dev), T, torch.relu(T @ self.N.to(T.dtype).T - self.c.to(T.dtype))], 1)

    def ambient(self, N, c):
        """creases n . x = c in the coordinates of the data"""
        n = N @ self.into.T; return n, c + n @ self.mu

    def fit(self, N, c, ridge=1e-6, chunk=10000):
        """All shifts at once: regression of the points on the normal coordinates and all hinges. The part of a point
        in the normal subspace is reproduced by its normal coordinates, so the hinges only carry shifts."""
        self.N, self.c, G, R = N, c, 0, 0
        for i in range(0, len(self.X), chunk):
            Z = self.features(self.T[i:i + chunk]); G = G + gram(Z, Z); R = R + gram(Z, self.X[i:i + chunk])
        W = torch.cholesky_solve(R, root(G, ridge))
        self.loss = float(torch.trace(self.C) * (len(self.X) - 1) - 2 * (W * R).sum() + (W * (G @ W)).sum())
        self.W = W.float(); self.S = self.W[self.d + 1:]; return self

    def sample(self):
        """a random sample of the points: normal coordinates, features, what the block leaves of the points, points"""
        ix = torch.randint(len(self.X), (self.points,), generator=self.g, device=dev) if self.points < len(self.X) else slice(None)
        T, X = self.T[ix], self.X[ix]; Z = self.features(T); return T, Z, X - Z @ self.W, X

    def starts(self, m):
        """m rough creases. Directions: a fold leaves moments shift x normal x normal in the data; directions are
        drawn at random with the squares of these moments as covariance, so more of them where the moments are
        large. Offsets: where the hinge explains most beyond a straight line."""
        T, F, E, _ = self.sample(); d = self.d; M = sum((T[i:i + 5000, :, None] * T[i:i + 5000, None, :]).reshape(-1, d * d).T @ E[i:i + 5000] for i in range(0, len(T), 5000)).reshape(d, -1).double()
        lam, U = torch.linalg.eigh(M @ M.T); n = (torch.randn(m, d, generator=self.g, dtype=torch.float64, device=dev) * lam.clamp(min=0).sqrt()) @ U.T
        n = (n / n.norm(dim=1, keepdim=True)).float(); Fi = torch.linalg.solve((F.T @ F).double(), F.T.double()).float(); grid = torch.linspace(-1.4, 1.4, 15, device=dev); c = []
        for some in n.split(1000):
            s, best = T @ some.T, []
            for x in grid:
                h = torch.relu(s - x); h = h - F @ (Fi @ h); best.append(((E.T @ h) ** 2).sum(0) / (h ** 2).sum(0).clamp(min=1e-4 * len(T)))
            c.append(grid[torch.stack(best).argmax(0)])
        return n, torch.cat(c)

    def turn(self, caution=0.3, solves=5, middle=1.0):
        """All creases and both subspaces by one regression. With the sides fixed, a small change of the normal
        coordinates by dt = x @ y and of the creases by dn_j, dc_j moves the points relative to the creases by
        m_j = dt . n_j + t . dn_j - dc_j and the block by dt @ line + sum_j (m_j on the far side of crease j) v_j,
        which is linear in everything that changes. What the block leaves of the points is regressed on this, with
        the shifts free to follow (everything the features explain is projected out).
        The only error of this picture are points that change sides. Of a crease with `dense` points per unit of
        distance, a movement m carries dense |m| points across, which are wrong by m^2 / 3 on average (times
        |v|^2): together 0.53 dense size m^2 for normally distributed m of root mean square `size`. This, with the
        size of the last movements, is the penalty of the regression. `caution` scales it: below 1, because the
        shifts make up for part of the error; 0.1 to 1 end at the same fit. Solved roughly by `solves` steps of
        conjugate gradients on a sample of the points.
        Offsets have a prior, normal around the middle of the data with the spread of the data (`middle` times its
        natural weight, one observation). A crease with evidence does not notice it; one that has left the data has
        no evidence, and the prior alone brings it back.
        Returns the new block, fitted; its normal subspace is what the changed map x -> t reads. self.promise is
        the fall of the fitting error if no point changed sides."""
        T, Z, E, X = self.sample(); k, d, P, N = len(self.c), self.d, torch.cat([T, -Z[:, :1]], 1), self.N; on = (Z[:, d + 1:] > 0).float(); n = len(X)
        Q = Z @ torch.linalg.solve_triangular(root(gram(Z, Z), 1e-5), eye(k + d + 1), upper=False).T.float()    # orthonormal basis of the features
        L, S = self.W[1:d + 1], self.S
        s2, dense = (S ** 2).sum(1), ((T @ N.T - self.c).abs() < 0.1).float().mean(0) / 0.2; g = caution * 0.53 * s2 * dense * self.size
        free = lambda U: U - Q @ (Q.T @ U); PP = gram(P, P).float() / n; C = gram(X, X) / n; C = C + 1e-4 * torch.trace(C) / len(C) * eye(len(C))
        prior = middle * self.loss / len(self.X) / X.shape[1] * n / len(self.X)                      # the weight of one observation: error per point and coordinate
        def moves(x, y):
            dt = X @ y; return P @ x.T + dt @ N.T, dt
        def back(m, dt, U):                                                                 # the penalty and the regression, back to the unknowns
            R = (U @ S.T) * on + m * g; return R.T @ P, X.T @ (R @ N + U @ L.T)
        def apply(p):
            m, dt = moves(*p); a, b = back(m, dt, free((m * on) @ S + dt @ L)); a[:, d] += prior * p[0][:, d]; return a, b
        H = sum(on[i:i + 5000].T @ (P[i:i + 5000, :, None] * P[i:i + 5000, None, :]).reshape(-1, (d + 1) ** 2) for i in range(0, len(P), 5000)).reshape(k, d + 1, d + 1)
        H = H * s2[:, None, None] + n * g[:, None, None] * PP; M = torch.linalg.inv((H + torch.diag_embed(1e-5 * H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True) + torch.cat([torch.full((d,), 1e-6 * n * float(s2.mean()), device=dev), torch.full((1,), prior, device=dev)]))).double()).float()     # every fold on its own, as preconditioner
        J = on.sum(0)[:, None] * S @ L.T; A = (N.T @ ((on.T @ on) * (S @ S.T)) @ N + N.T @ J + J.T @ N + n * (L @ L.T + (N * g[:, None]).T @ N)).double(); A = A + 1e-5 * torch.trace(A) / d * eye(d); Ci, Ai = torch.linalg.inv(C).float(), torch.linalg.inv(A).float()
        pre = lambda r: ((M @ r[0][:, :, None])[..., 0], Ci @ r[1] @ Ai); dot = lambda a, b: (a[0] * b[0]).sum() + (a[1] * b[1]).sum(); add = lambda a, f, b: (a[0] + f * b[0], a[1] + f * b[1])
        x = (torch.zeros(k, d + 1, device=dev), torch.zeros(len(C), d, device=dev)); b = back(torch.zeros(n, k, device=dev), None, free(E)); b[0][:, d] -= prior * self.c; r = b; z = pre(r); p, rz = z, dot(r, z)
        for _ in range(solves):
            q = apply(p); f = dot(p, q)
            if not f > 0:                                                               # rounding has used up the directions
                break
            f = rz / f; x = add(x, f, p); r = add(r, -f, q); z = pre(r); new = dot(r, z); p, rz = add(z, new / rz, p), new
        m, _ = moves(*x); size = m.pow(2).mean(0).sqrt(); self.promise = float(dot(x, b) + dot(x, r) + n * (size ** 2 * g).sum()) * len(self.X) / n
        x, y = x; into = self.into + y.double(); B = Block(self.data, d, into, self.points); B.g = self.g; B.size = (self.size * size).sqrt()
        nn, c = (((N + x[:, :d]).double() @ into.T) @ B.Vt) * B.sd, self.c + x[:, d]; size = nn.norm(dim=1); return B.fit((nn / size[:, None]).float(), (c / size).float())

    def kept(self, X, chunk=10000):
        """Share of the variance of X lost when a point is kept as its d normal coordinates and the block gives
        the rest from them."""
        X = X - self.mu; return float(sum(((x - self.features(x @ self.into) @ self.W.double()) ** 2).sum() for x in X.split(chunk)) / ((X - X.mean(0)) ** 2).sum())

    def folds(self):
        """normals, offsets and shifts in the coordinates of the data (relative to mu), shifts exactly in the shift
        subspace, and the slope of every hinge's straight-line part"""
        S = self.S.double(); S = S - S @ self.Vt @ self.Vt.T; s = self.T @ self.N.T - self.c; sc = s - s.mean(0)
        return self.N.double() @ self.into.T, self.c.double(), S, ((sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)).double()

    def ops(self):
        """The block as undo operations for sheet_controls.refold / reconstruction_error (NumPy): every hinge minus
        its own straight-line part, as two folds. They all commute."""
        n, c, S, beta = self.folds(); c = c + n @ self.mu; a = lambda *x: torch.cat(x).cpu().numpy(); return list(zip(a(n, -n), a(c, -c), a((1 - beta)[:, None] * S, beta[:, None] * S)))

    def error(self, X, chunk=10000):
        """The metric (sheet_controls.reconstruction_error) for this block: undo every hinge minus its own
        straight-line part, keep the top d principal directions of the unfolded fitting points, fold back,
        compare with the points X. Share of their variance that is lost."""
        n, c, S, beta = self.folds(); bend = lambda x: (lambda s: (torch.relu(s) - beta * s) @ S)(x @ n.T - c); X = X - self.mu
        U = torch.cat([(x.double() - bend(x.double())).float() for x in self.X.split(chunk)]); m = U.double().mean(0); B = torch.linalg.eigh(torch.cov(U.double().T))[1][:, -self.d:]; lost = 0.0
        for x in X.split(chunk):
            y = (x - bend(x) - m) @ B @ B.T + m; lost += float(((y + bend(y) - x) ** 2).sum())
        return lost / float(((X - X.mean(0)) ** 2).sum())


def centred(X):
    """what a Block needs of the points: centred in single precision, their mean and covariance"""
    X = f64(X); mu = X.mean(0); return (X - mu).float(), mu, torch.cov(X.T)


def peel_block(X, folds, d, budget=100, normal=None, points=None, seed=0, report=None):
    """A block of `folds` folds with a normal subspace of d dimensions, fitted to the points X. budget: the search
    budget, the number of steps. normal: basis of the normal subspace to start from; None: PCA's. points: size of
    the first samples, default 6 per fold; it doubles when a step achieves less than a quarter of what it promised
    on its sample, that is, when the sample no longer speaks for all points. report(step, block): called after
    every step."""
    B = Block(centred(X), d, None if normal is None else f64(normal), points or max(6 * folds, 10000), seed).fit(torch.zeros(0, d, device=dev), torch.zeros(0, device=dev))
    B.fit(*B.starts(folds)); B.size = torch.full((folds,), 0.3, device=dev)
    for i in range(1, budget + 1):
        A = B.turn()
        if B.loss - A.loss < 0.25 * B.promise and B.points < len(B.X):
            A.points = 2 * B.points
        B = A
        if report:
            report(i, B)
    return B
