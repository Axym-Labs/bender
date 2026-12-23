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


def gram(A, B, chunk=5000):
    """A' B in single precision, summed over chunks of points in double"""
    return sum((A[i:i + chunk].T @ B[i:i + chunk]).double() for i in range(0, len(A), chunk))


class Block:
    """The two subspaces of a strict block for the points X (float64 tensor). N (k, d), c (k,): the creases
    N . t = c, with unit normals, in the whitened normal coordinates t."""
    def __init__(self, X, d, normal=None, C=None):
        """normal: basis (D x d) of the normal subspace; None: PCA's top d directions."""
        self.X, self.d, self.mu = X, d, X.mean(0); self.C = C = torch.cov(X.T) if C is None else C
        Bn = torch.linalg.eigh(C)[1][:, -d:] if normal is None else torch.linalg.qr(normal)[0]
        lam, U = torch.linalg.eigh(Bn.T @ C @ Bn); V = torch.linalg.qr(Bn, mode="complete")[0]
        self.Vt, self.Vy, self.sd = Bn @ U, V[:, d:], lam.sqrt()                          # bases of the normal and the shift subspace
        T, Y = self.coordinates(X); self.T, self.Y = T.float(), Y.float(); self.one = torch.ones(len(X), 1, device=dev)

    def coordinates(self, X):
        """whitened normal coordinates and shift coordinates of the points X"""
        return (X - self.mu) @ self.Vt / self.sd, (X - self.mu) @ self.Vy

    def ambient(self, N, c):
        """creases n . x = c in the coordinates of the data"""
        n = (N / self.sd) @ self.Vt.T; return n, c + n @ self.mu

    def fit(self, N, c, ridge=1e-6):
        """All shifts at once: regression of the shift coordinates on all hinges and the normal coordinates."""
        self.N, self.c, k = N, c, len(c); Z = torch.cat([self.one, self.T, torch.relu(self.T @ N.T - c)], 1); G = gram(Z, Z)
        self.root = torch.linalg.cholesky(G + ridge * torch.trace(G) / len(G) * eye(len(G)))
        W = torch.cholesky_solve(gram(Z, self.Y), self.root).float(); self.Z, self.line, self.S = Z, W[:self.d + 1], W[self.d + 1:]
        self.left = self.Y - Z @ W; self.loss = float((self.left.double() ** 2).sum()); return self

    def starts(self, m, seed=0):
        """m rough creases. Directions: a fold leaves moments shift x normal x normal in the data; directions are
        drawn at random with the squares of these moments as covariance, so more of them where the moments are
        large. Offsets: where the hinge explains most beyond a straight line."""
        T, E, d, g = self.T, self.left, self.d, torch.Generator(device=dev).manual_seed(seed); M = 0
        for i in range(0, len(T), 5000):
            t = T[i:i + 5000]; M = M + (t[:, :, None] * t[:, None, :]).reshape(len(t), d * d).T @ E[i:i + 5000]
        M = M.reshape(d, -1).double(); lam, U = torch.linalg.eigh(M @ M.T); n = (torch.randn(m, d, generator=g, dtype=torch.float64, device=dev) * lam.clamp(min=0).sqrt()) @ U.T
        n = (n / n.norm(dim=1, keepdim=True)).float(); F = torch.cat([self.one, T], 1); Fi = torch.linalg.solve(gram(F, F), F.T.double()).float(); s, best = T @ n.T, []; grid = torch.linspace(-1.4, 1.4, 15, device=dev)
        for c in grid:
            h = torch.relu(s - c); h = h - F @ (Fi @ h); best.append(((E.T @ h) ** 2).sum(0) / (h ** 2).sum(0).clamp(min=1e-4 * len(T)))
        return n, grid[torch.stack(best).argmax(0)]

    def turn(self, reach, damping=0.01, solves=10, rank=200):
        """All creases by one regression. With the sides fixed, a small change of n_j and c_j changes the block by
        ((dn_j . t - dc_j) on the far side of crease j) v_j, which is linear in all of them together. What is left
        is regressed on these terms, with the shifts free to follow (everything the hinges explain is projected
        out). `solves` steps of conjugate gradients solve it roughly: the sides change anyway. No fold moves by
        more than `reach`. Returns the new creases."""
        k, d, P = len(self.c), self.d, torch.cat([self.T, -self.one], 1); on = (self.Z[:, d + 1:] > 0).float()
        Q = self.Z @ torch.linalg.solve_triangular(self.root, eye(len(self.root)), upper=False).T.float()       # orthonormal basis of the hinges and the line
        V = torch.linalg.eigh((self.S.T @ self.S).double())[1][:, -rank:].float(); S, E = self.S @ V, self.left @ V          # the directions the shifts span
        change = lambda x: ((P @ x.T) * on) @ S; back = lambda U: ((U @ S.T) * on).T @ P; free = lambda U: U - Q @ (Q.T @ U)
        H = sum(on[i:i + 5000].T @ (P[i:i + 5000, :, None] * P[i:i + 5000, None, :]).reshape(-1, (d + 1) ** 2) for i in range(0, len(P), 5000)).reshape(k, d + 1, d + 1)
        s2 = (S ** 2).sum(1); H = H * s2[:, None, None]; g = damping * H.diagonal(dim1=1, dim2=2).clamp(min=1e-3 * len(P) * float(s2.mean()))
        M = torch.linalg.inv(H + 1.01 * torch.diag_embed(g)); pre = lambda r: (M @ r[:, :, None])[..., 0]                    # every fold on its own, as preconditioner
        x = torch.zeros(k, d + 1, device=dev); r = back(E); z = pre(r); p, rz = z, (r * z).sum()
        for _ in range(solves):
            q = back(free(change(p))) + g * p; a = rz / (p * q).sum(); x = x + a * p; r = r - a * q; z = pre(r); new = (r * z).sum(); p, rz = z + new / rz * p, new
        x[:, :d] -= (x[:, :d] * self.N).sum(1, keepdim=True) * self.N; x = x * (reach / x.norm(dim=1).clamp(min=reach))[:, None]
        n = self.N + x[:, :d]; size = n.norm(dim=1); return n / size[:, None], (self.c + x[:, d]) / size

    def update(self, ridge=1e-4, rank=250, chunk=2500):
        """Both subspaces, re-estimated from the folds. The block is a folded sheet x = g(t). Every point is placed
        at its nearest position on the sheet, t + dt with dt = (J J')^-1 J (x - g(t)), J the slopes of the sheet at t;
        dt is regressed on x, which turns the map x -> t and with it the normal subspace. The step is halved until
        the fitting error falls. Returns the new block, fitted, with the same creases."""
        L = self.line[1:]; V = torch.linalg.eigh((self.S.T @ self.S + L.T @ L).double())[1][:, -rank:].float(); S, L, E = self.S @ V, L @ V, self.left @ V
        on, sd2, dt = (self.Z[:, self.d + 1:] > 0).float(), torch.diag(self.sd ** 2).float(), []
        for i in range(0, len(E), chunk):
            J = L + (on[i:i + chunk, None, :] * self.N.T) @ S                               # (points, d, shift directions)
            dt.append(torch.linalg.solve(J @ J.transpose(1, 2) + sd2, J @ E[i:i + chunk, :, None])[..., 0])
        dt = torch.cat(dt).double(); D = len(self.C); step = 1.0
        turn = torch.linalg.solve(self.C + ridge * torch.trace(self.C) / D * eye(D), (self.X - self.mu).T @ (dt - dt.mean(0)) / (len(dt) - 1))
        while step > 0.1:
            M = self.Vt / self.sd + step * turn; B = Block(self.X, self.d, M, self.C); n = ((self.N.double() @ M.T) @ B.Vt) * B.sd; size = n.norm(dim=1)
            if B.fit((n / size[:, None]).float(), (self.c / size).float()).loss < self.loss:
                return B
            step /= 2
        return self

    def kept(self, X):
        """Share of the variance of X lost when a point is kept as its d normal coordinates and the block gives
        the shift coordinates from them."""
        T, Y = self.coordinates(X); Z = torch.cat([torch.ones(len(X), 1, dtype=torch.float64, device=dev), T, torch.relu(T @ self.N.double().T - self.c)], 1)
        return float(((Y - Z @ torch.cat([self.line, self.S]).double()) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())

    def ops(self):
        """The block as undo operations for sheet_controls.refold / reconstruction_error (NumPy): every hinge minus
        its own straight-line part, as two folds. They all commute."""
        s = self.T @ self.N.T - self.c; sc = s - s.mean(0); beta = ((sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)).double()[:, None]; n, c = self.ambient(self.N.double(), self.c.double())
        u = self.S.double() @ self.Vy.T; a = lambda x: x.cpu().numpy(); return list(zip(a(torch.cat([n, -n])), a(torch.cat([c, -c])), a(torch.cat([(1 - beta) * u, beta * u]))))

    def error(self, X):
        """The metric (sheet_controls.reconstruction_error) for this block: undo every hinge minus its own
        straight-line part, keep the top d principal directions of the unfolded fitting points, fold back,
        compare with the points X. Share of their variance that is lost."""
        N, c, S = self.N.double(), self.c.double(), self.S.double(); s = self.T.double() @ N.T - c; sc = s - s.mean(0); beta = (sc * torch.relu(s)).sum(0) / (sc ** 2).sum(0)
        bend = lambda A: ((lambda s: torch.relu(s) - beta * s)(A / self.sd @ N.T - c)) @ S; both = lambda X: ((X - self.mu) @ self.Vt, (X - self.mu) @ self.Vy)
        unfold = lambda A, Y: torch.cat([A, Y - bend(A)], 1); U = unfold(*both(self.X)); A, Y = both(X); m = U.mean(0); B = torch.linalg.eigh(torch.cov(U.T))[1][:, -self.d:]
        K = (unfold(A, Y) - m) @ B @ B.T + m; return float((((K[:, :self.d] - A) ** 2).sum() + ((K[:, self.d:] + bend(K[:, :self.d]) - Y) ** 2).sum()) / ((X - X.mean(0)) ** 2).sum())


def peel_block(X, folds, d, budget=80, updates=4, normal=None, seed=0, report=None):
    """A block of `folds` folds with a normal subspace of d dimensions, fitted to the points X. budget: the search
    budget, the number of steps. updates: the subspaces are re-estimated in every so many-th step; 0: never.
    normal: basis of the normal subspace to start from; None: PCA's. report(step, block): called after every step."""
    B = Block(f64(X), d, None if normal is None else f64(normal)); B.fit(torch.zeros(0, d, device=dev), torch.zeros(0, device=dev)); B.fit(*B.starts(folds, seed)); reach = 0.3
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
