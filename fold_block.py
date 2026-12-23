"""One strict block of parallel folds, built forward by regressions, on the GPU.

All normals lie in the normal subspace (d dimensions), all shifts in the shift subspace, orthogonal to
it, so n_j . v_i = 0 for every pair and the normal coordinates never move. The block is
    shift coordinates = b + L normal coordinates + sum_j v_j relu(n_j . normal coordinates - c_j).

There is no gradient descent. The block is piecewise linear, and every part of it is the answer to a linear
regression once the other parts are known:
    shifts      given the creases                                                          Block.fit
    creases     all n_j, c_j together, given which side of every crease each point is on   Block.turn
    subspaces   given where on the folded sheet each point lies                            Block.update

The block has a set number of folds. All of them start at once, roughly placed from the third moments of the
data (Block.starts); then the regressions alternate. The search budget is the number of steps: in each, all
creases are turned and all shifts refitted, and in every fourth both subspaces are re-estimated. PCA's
choice, the top d principal directions for the normals, is only where the subspaces start; without folds they
stay there.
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
    def __init__(self, data, d, normal=None, points=25000, seed=0):
        """data: from centred(). normal: basis (D x d) of the normal subspace; None: PCA's top d directions.
        points: size of the random samples on which creases and subspaces are regressed."""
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

    def turn(self, reach, damping=0.01, solves=5, rank=200):
        """All creases by one regression. With the sides fixed, a small change of n_j and c_j changes the block by
        ((dn_j . t - dc_j) on the far side of crease j) v_j, which is linear in all of them together. What is left
        is regressed on these terms, with the shifts free to follow (everything the hinges explain is projected
        out). A random sample of the points and `solves` steps of conjugate gradients solve it roughly: the sides
        change anyway. No fold moves by more than `reach`. Returns the new creases."""
        T, Z, E, _ = self.sample(); k, d, P = len(self.c), self.d, torch.cat([T, -Z[:, :1]], 1); on = (Z[:, d + 1:] > 0).float()
        Q = Z @ torch.linalg.solve_triangular(root(gram(Z, Z), 1e-5), eye(k + d + 1), upper=False).T.float()    # orthonormal basis of the features
        V = torch.linalg.qr(self.S.T @ (self.S @ torch.randn(self.S.shape[1], min(rank, *self.S.shape), generator=self.g, device=dev)))[0]; S, E = self.S @ V, E @ V       # the main directions of the shifts
        change = lambda x: ((P @ x.T) * on) @ S; back = lambda U: ((U @ S.T) * on).T @ P; free = lambda U: U - Q @ (Q.T @ U)
        H = sum(on[i:i + 5000].T @ (P[i:i + 5000, :, None] * P[i:i + 5000, None, :]).reshape(-1, (d + 1) ** 2) for i in range(0, len(P), 5000)).reshape(k, d + 1, d + 1)
        s2 = (S ** 2).sum(1); H = H * s2[:, None, None]; g = damping * H.diagonal(dim1=1, dim2=2).clamp(min=1e-3 * len(P) * float(s2.mean()))
        M = torch.linalg.inv(H + 1.01 * torch.diag_embed(g)); pre = lambda r: (M @ r[:, :, None])[..., 0]                    # every fold on its own, as preconditioner
        x = torch.zeros(k, d + 1, device=dev); r = back(free(E)); z = pre(r); p, rz = z, (r * z).sum()
        for _ in range(solves):
            q = back(free(change(p))) + g * p; a = rz / (p * q).sum(); x = x + a * p; r = r - a * q; z = pre(r); new = (r * z).sum(); p, rz = z + new / rz * p, new
        x[:, :d] -= (x[:, :d] * self.N).sum(1, keepdim=True) * self.N; x = x * (reach / x.norm(dim=1).clamp(min=reach))[:, None]
        n = self.N + x[:, :d]; size = n.norm(dim=1); return n / size[:, None], (self.c + x[:, d]) / size

    def update(self, ridge=1e-4, rank=250, chunk=1000):
        """Both subspaces, re-estimated from the folds. The block is a folded sheet x = g(t). Every point of a sample
        is placed at its nearest position on the sheet, t + dt with dt = (J J')^-1 J (x - g(t)), J the slopes of the
        sheet at t; dt is regressed on x, which turns the map x -> t and with it the normal subspace. The step is
        halved until the fitting error falls. Returns the new block, fitted, with the same creases."""
        L = self.W[1:self.d + 1]; V = torch.linalg.eigh((self.S.T @ self.S + L.T @ L).double())[1][:, -rank:].float(); S, L = self.S @ V, L @ V
        T, Z, E, X = self.sample(); E, on, dt = E @ V, (Z[:, self.d + 1:] > 0).float(), []
        for i in range(0, len(E), chunk):
            J = L + (on[i:i + chunk, None, :] * self.N.T) @ S                               # (points, d, directions)
            dt.append(torch.linalg.solve(J @ J.transpose(1, 2), J @ E[i:i + chunk, :, None])[..., 0])
        dt = torch.cat(dt); C = (X.T @ X).double(); step = 1.0; turn = torch.linalg.solve(C + ridge * torch.trace(C) / len(C) * eye(len(C)), (X.T @ (dt - dt.mean(0))).double())
        while step > 0.1:
            M = self.into + step * turn; B = Block(self.data, self.d, M, self.points); B.g = self.g; n = ((self.N.double() @ M.T) @ B.Vt) * B.sd; size = n.norm(dim=1)
            if B.fit((n / size[:, None]).float(), (self.c / size).float()).loss < self.loss:
                return B
            step /= 2
        return self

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


def peel_block(X, folds, d, budget=80, updates=4, normal=None, points=25000, seed=0, report=None):
    """A block of `folds` folds with a normal subspace of d dimensions, fitted to the points X. budget: the search
    budget, the number of steps. updates: the subspaces are re-estimated in every so many-th step; 0: never.
    normal: basis of the normal subspace to start from; None: PCA's. report(step, block): called after every step."""
    B = Block(centred(X), d, None if normal is None else f64(normal), points, seed).fit(torch.zeros(0, d, device=dev), torch.zeros(0, device=dev)); B.fit(*B.starts(folds)); reach = 0.3
    for i in range(1, budget + 1):
        N, c, old = B.N, B.c, B.loss
        if B.fit(*B.turn(reach)).loss > old:                                              # a step that does not lower the fitting error is taken back
            B.fit(N, c); reach /= 2
        else:
            reach = min(1.5 * reach, 1.0)
        if updates and i % updates == 0:
            B = B.update()
        if report:
            report(i, B)
    return B
