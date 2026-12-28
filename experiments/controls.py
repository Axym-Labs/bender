"""Controls with known truth. Every change to the method should pass these before MNIST is run again.

    ./run.sh controls folded      # sheets with known folds: does the error reach that of the true folds?
    ./run.sh controls foldfree    # data without folds: the error must not fall below PCA's (last case is a known failure)
    --cases 0 3 runs these cases only; the cases are independent and can run side by side.

The folded sheets come from the assumed generative process itself: a network that is not fitted but given (`process`, a BENDER): a simple density on a flat sheet of d dimensions in R^100
and one block of known parallel folds, all normals in the sheet and all shifts off it. Its generative path makes the data, its forward path is the truth the fitted network is compared
with. In the last four cases the folds put 0.5 to 0.75 of the variance off the sheet, so that PCA's top d directions are far from it. The fitted block gets 40 times as many folds.
"""

import time

import numpy as np
import torch

import blocks
from bender import BENDER, Config

D = 100
unit = lambda v: v / np.linalg.norm(v)
f64 = lambda a: (
    a.to(blocks.dev, torch.float64)
    if torch.is_tensor(a)
    else torch.as_tensor(np.asarray(a), dtype=torch.float64, device=blocks.dev)
)


class Flat:
    """A simple density on a flat sheet of d dimensions: 'uniform', 'clusters', or anything else: heavy-tailed. spectrum: sds of the sheet coordinates. Draws continue from call to
    call with the generator given at the start, whatever is passed to `sample`."""

    def __init__(self, kind, d, rng, spectrum=None):
        self.kind, self.d, self.rng, self.sd = (
            kind,
            d,
            rng,
            np.ones(d) if spectrum is None else spectrum,
        )
        m = min(9, d)
        self.centres = np.zeros((10, d))
        self.centres[:, :m] = 2.0 * rng.normal(size=(10, m))

    def sample(self, n, generator=None):
        r, d = self.rng, self.d
        z = (
            r.uniform(-np.sqrt(3), np.sqrt(3), size=(n, d))
            if self.kind == "uniform"
            else self.centres[r.integers(10, size=n)] + r.normal(size=(n, d))
            if self.kind == "clusters"
            else r.exponential(size=(n, d)) - 1.0
        )
        return f64(z * self.sd)


def known_block(A, n, c, u):
    """Parallel folds as a block of blocks/block.py. A: orthonormal basis of the directions the block carries in (D x d). n: normals (k x D, in the span of A), c: offsets, u: shifts
    (k x D, perpendicular to A). Its decoder is x = t A' + sum_j relu(n_j . x - c_j) u_j; coordinates, unfold and fold of the block are the truth."""
    k, (D_, d) = len(c), A.shape
    return blocks.Block(blocks.Dense(D_), d).load(
        {
            "b": f64(np.zeros(D_)),
            "L": f64(A.T)[None],
            "N": f64((np.reshape(n, (k, D_)) @ A).T)[None],
            "c": f64(c),
            "V": f64(np.reshape(u, (k, D_)))[None],
            "normal": f64(A),
            "read": f64(A),
        }
    )


def process(kind, d, k, seed=11, spectrum=None, off_share=None):
    """The assumed generative process with known truth: a density `kind` on a flat sheet, bent by one block of k parallel folds. off_share: shifts rescaled so that the folds put about
    this share of the total variance off the sheet. Returns the network (BENDER), that share, and a basis of the sheet."""
    rng = np.random.default_rng(seed)
    A, _ = np.linalg.qr(rng.normal(size=(D, d)))
    flat = Flat(kind, d, rng, spectrum)

    def build(scale):
        r2 = np.random.default_rng(seed + 1)
        z = flat.sample(4000)
        pool = z.cpu().numpy() @ A.T
        n, c, u = [], [], []
        for _ in range(k):
            a = unit(A @ unit(r2.normal(size=d)))
            r2.normal(size=D)
            v = r2.normal(size=D)
            v = unit(v - A @ (A.T @ v)) * r2.uniform(0.3, 0.8) * scale
            n.append(a)
            u.append(v)
            c.append(a @ pool[r2.integers(len(pool))])
        B = known_block(A, n, c, u)
        x = B.decode(z)[0].cpu().numpy()
        off = x - x @ A @ A.T
        return B, off.var(0).sum() / x.var(0).sum()

    scale = 1.0
    if off_share is not None:
        for _ in range(12):
            scale *= np.sqrt(off_share / build(scale)[1])
    B, share = build(scale)
    return (
        BENDER.known(Config(colours=1, size=10, latent=d, folds=k), [B], flat),
        share,
        A,
    )


def flat_error(Uf, Ut, Xt, d, fold=lambda y: y):
    """Keep the top d principal directions of the data, `fold`, and compare with the test data: the share of its variance that is lost. Without folds this is PCA with d components;
    with the data unfolded by the true block and `fold` its folding, it is the error of the truth."""
    Uf, Ut, Xt = f64(Uf), f64(Ut), f64(Xt)
    mu = Uf.mean(0)
    V = torch.linalg.eigh(torch.cov((Uf - mu).T))[1][:, -d:]
    return float(
        ((fold((Ut - mu) @ V @ V.T + mu) - Xt) ** 2).sum()
        / ((Xt - Xt.mean(0)) ** 2).sum()
    )


def fit(X, latent, folds, a):
    return BENDER(
        Config(
            colours=1, size=10, latent=latent, folds=folds, rounds=a.rounds, seed=a.seed
        )
    ).fit_block(X)


FOLDED = [
    ("uniform", 50, 10, {}),
    ("clusters", 50, 10, {}),
    ("sparse", 50, 10, {}),
    ("uniform", 20, 10, {}),
    (
        "uniform",
        50,
        30,
        {"spectrum": 5.0 * np.arange(1, 51) ** -0.75, "off_share": 0.095},
    ),
    ("uniform", 50, 10, {"off_share": 0.3}),
    ("uniform", 50, 10, {"off_share": 0.6}),
    ("clusters", 50, 10, {"off_share": 0.6}),
    ("sparse", 50, 10, {"off_share": 0.6}),
]


def folded(i, a):
    kind, d, k, kw = FOLDED[i]
    true, share, A = process(kind, d, k, **kw)
    r = np.random.default_rng(5)
    T = true.block
    Xf, _, Xt = [
        x + 0.01 * f64(r.standard_normal(tuple(x.shape)))
        for x in (true.generate(40000), true.generate(10000), true.generate(10000))
    ]  # noise after folding, in all directions
    t0 = time.time()
    net = fit(Xf, d, 40 * k, a)
    dt = time.time() - t0
    B = net.block
    S = T.coordinates(Xt) @ T.N[0] - T.c
    R = (
        Xt @ (B.read @ B.N[0]).double()
    )  # where every test point lies relative to every true crease, and to every fitted one
    found = int(
        (
            torch.corrcoef(torch.cat([R.T, S.T]))[: len(B.c), len(B.c) :].abs().amax(0)
            > 0.95
        ).sum()
    )
    print(
        f"{i} {kind}, d={d}, {k} folds, {share:.2f} of the variance off the sheet: error PCA {flat_error(Xf, Xt, Xt, d):.5f} -> block {net.error(Xt):.5f}, "
        f"true folds undone, then PCA {flat_error(T.unfold(Xf), T.unfold(Xt), Xt, d, T.fold):.5f}; found {found} of {k}; normal subspace shares {float(((B.normal.double().T @ f64(A)) ** 2).sum()):.1f} of {d} dimensions with the sheet ({dt:.0f} s)",
        flush=True,
    )


rng = np.random.default_rng(7)
A = np.linalg.qr(np.random.default_rng(11).normal(size=(100, 50)))[0]
cen = np.zeros((10, 50))
cen[:, :9] = 2 * np.random.default_rng(12).normal(size=(10, 9))
sd = 2.0 * np.arange(1, 101) ** -0.7
mix = np.linalg.qr(np.random.default_rng(3).normal(size=(100, 100)))[0]
noise = lambda n: 0.01 * rng.standard_normal((n, 100))
FOLDFREE = [
    ("flat uniform sheet", lambda n: rng.uniform(-1.7, 1.7, (n, 50)) @ A.T + noise(n)),
    (
        "flat clustered sheet",
        lambda n: (
            (cen[rng.integers(10, size=n)] + rng.normal(size=(n, 50))) @ A.T + noise(n)
        ),
    ),
    (
        "flat heavy-tailed sheet",
        lambda n: (rng.exponential(size=(n, 50)) - 1) @ A.T + noise(n),
    ),
    ("Gaussian, decaying spectrum", lambda n: rng.standard_normal((n, 100)) * sd),
    (
        "KNOWN FAILURE: linear mix of heavy-tailed sources, no sheet",
        lambda n: ((rng.exponential(size=(n, 100)) - 1) @ mix.T) * sd,
    ),
]


def foldfree(i, a):
    name, f = FOLDFREE[i]
    Xf, Xt = f(50000), f(10000)
    net = fit(Xf, 50, 100, a)
    print(
        f"{i} {name}: error PCA {flat_error(Xf, Xt, Xt, 50):.5f} -> block {net.error(Xt):.5f} (right answer: no gain; a sheet can gain a little by winding through a cloud)",
        flush=True,
    )


def configure(ap):
    ap.add_argument("what", choices=["folded", "foldfree"])
    ap.add_argument("--cases", type=int, nargs="+", help="default: all")
    ap.add_argument("--rounds", type=int, default=60, help="search budget")
    ap.add_argument("--seed", type=int, default=0)


def run(a, ap):
    case, cases = (folded, FOLDED) if a.what == "folded" else (foldfree, FOLDFREE)
    for i in a.cases or range(len(cases)):
        case(i, a)
