"""Train BENDER by backpropagation through the same blocks in both directions."""

import torch

from bender import BENDER, Config
from blocks import DEFAULT_CG_STEPS, Block, Dense, dev
from training.priors import sheet_priors


class Learned(Block):
    """A block whose sheet and encoder are parameters (s.w). `sheet` sets the sheet of the Block from them, so that everything a Block can do holds for it; `encode` is the encoder as trained."""

    def __init__(s, maps, latent, encoder="back"):
        super().__init__(maps, latent)
        s.kind, s.w, s.centre = (
            encoder,
            {},
            torch.nn.functional.one_hot(torch.tensor(maps.window // 2), maps.window)
            .float()
            .to(dev)[:, None, None],
        )

    def start(s, X, folds, passes):
        """a flat sheet with the principal directions of the inputs X (rows) as normal subspace, random creases, shifts of zero"""
        maps, M = s.maps, s.M
        C, w = maps.patch_dim, maps.window
        x = maps.rows(maps.split(X[: 50000 // maps.locations] - X.mean(0))).double()
        lam, U = torch.linalg.eigh(x.T @ x / len(x))
        U, sd = U[:, -M:].float(), lam[-M:].sqrt().float()
        z = lambda *n: torch.zeros(*n, device=dev)
        s.w = {
            "Q": U,
            "A": torch.diag(sd),
            "read": U / sd,
            "b": z(C),
            "L": z(w, M, C),
            "V": z(w, folds, C),
            "N": torch.randn(w, M, folds, device=dev) / (3 * M * w) ** 0.5,
            "c": torch.randn(folds, device=dev) / 3**0.5,
        }
        for i in range(0 if s.kind == "project" else passes):
            s.w[f"K.{i}"], s.w[f"R.{i}"] = (
                (torch.diag(0.5 / sd**2), z(M, M))
                if s.kind == "back"
                else (U / sd, torch.full((1,), -0.5, device=dev))
            )
        return s.sheet()

    def parameters(s):
        return [
            v.requires_grad_()
            for k, v in s.w.items()
            if s.kind != "project" or k != "read"
        ]

    def sheet(s):
        """The sheet from the parameters. The normal subspace is the span of Q; there the image is t A alone: skip path and shifts are made exactly perpendicular to it. Called after every change of the parameters"""
        w = s.w
        Q, R = torch.linalg.qr(w["Q"])
        if s.kind == "project":
            Q = Q * R.diagonal().sign()
        out = lambda W: W - (W @ Q) @ Q.T
        s.normal, s.read, s.first, s.b, s.N, s.c = (
            Q,
            Q @ torch.linalg.inv(w["A"]),
            w["read"],
            w["b"],
            w["N"],
            w["c"],
        )
        s.L, s.V, s.steps = (
            out(w["L"]) + s.centre * (w["A"] @ Q.T),
            out(w["V"]),
            [(w[f"K.{i}"], w[f"R.{i}"]) for i in range(len(w) // 2 - 4)],
        )
        return s

    def encode(s, X, **how):
        if s.kind == "project":
            return Block.encode(s, X, **how)
        m, b, out = s.maps, s.maps.shape(s.b), []
        for x in X.split(max(1, 64000 // m.locations)):
            if s.kind == "stack":
                z = x
                for K, R in s.steps:
                    z = z + R * m.apply(s.activations(m.mix(z, K))[0], s.V)
                out.append(m.mix(z - b, s.first))
                continue
            t = m.mix(x - b, s.first)
            move = torch.zeros_like(t)
            for K, R in s.steps:
                y, on = s.decode(t)
                move = m.mix(s.back(x - y, on), K) + m.mix(move, R)
                t = t + move
            out.append(t)
        return torch.cat(out)

    def state(s):
        return {n: v.detach().clone() for n, v in s.w.items()} | (
            {"phi": s.phi} if s.phi != "relu" else {}
        )

    def load(s, state):
        s.phi = state.get("phi", "relu")
        s.w = {n: v.to(dev) for n, v in state.items() if n not in ("mean", "phi")}
        return s.sheet()


def network(
    X,
    shape,
    block,
    latent,
    folds,
    passes=None,
    encoder="project",
    patch=4,
    kernel=3,
    kind=Learned,
    *,
    cg_steps=DEFAULT_CG_STEPS,
    phi="relu",
):
    """A BENDER to be trained, for images X (rows). latent, folds: one number per block, from the image inwards; every block starts at the principal directions of its inputs"""
    net = BENDER(
        Config(
            **shape,
            block=block,
            patch=patch,
            kernel=kernel,
            latent=latent[-1],
            folds=folds[0],
            phi=phi,
        )
    )
    assert len(latent) == 1 or block == "dense", "several blocks: dense only"
    maps, x = net.maps, X
    if passes is None:
        passes = 2 + 2 * cg_steps if encoder == "project" else 3
    if encoder == "project":
        if cg_steps < 1 or passes < 1 or passes % (2 + 2 * cg_steps):
            raise ValueError(
                "Projection passes must be a positive multiple of 2 + 2 * cg_steps"
            )
        net.config.passes, net.config.cg_steps = passes, cg_steps
    for M, k in zip(latent, folds, strict=True):
        layer = kind(maps, M, encoder).start(x, k, passes)
        layer.phi = phi
        if encoder == "project":
            layer.passes, layer.cg_steps = passes, cg_steps
        net.blocks.append(layer)
        maps = Dense(M)
        with torch.no_grad():
            x = net.blocks[-1].encode(net.blocks[-1].split(x))
    return net


def train(
    net,
    X,
    epochs,
    batch=256,
    lr=1e-3,
    report=None,
    *,
    priors="both",
    objective=None,
    extra_parameters=(),
):
    """Adam on reconstruction through all blocks plus local sheet priors. Optional objective(net, batch, progress) returns a loss in per-image SSE units before sheet priors."""
    par = [p for B in net.blocks for p in B.parameters()] + list(extra_parameters)
    opt = torch.optim.Adam(par, lr=lr)
    each = len(X) // batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=epochs * each, pct_start=0.05
    )
    sheets = lambda: [B.sheet() for B in net.blocks]
    rng = torch.Generator(device=X.device).manual_seed(torch.initial_seed())
    for ep in range(1, epochs + 1):
        with torch.no_grad():
            sheets()
            terms = sheet_priors(net, X, priors, rng)
        for step, ix in enumerate(
            torch.randperm(len(X), device=dev)[: each * batch].split(batch)
        ):
            sheets()
            x = X[ix]
            if objective is None:
                loss = (x - net.decode(net.encode(x))).square().sum() / batch
            else:
                progress = ((ep - 1) * each + step) / max(1, epochs * each - 1)
                loss = objective(net, x, progress)
            for term in terms:
                loss = loss + term.loss(batch, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(par, 10.0)
            opt.step()
            sch.step()
        if report:
            with torch.no_grad():
                sheets()
                report(ep)
    for p in par:
        p.requires_grad_(False)
    sheets()
    return net
