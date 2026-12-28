"""Token BENDER and its matched patch autoencoder."""

import json
from pathlib import Path

import torch

from baselines.token import TransformerAE
from blocks.token import TokenBENDER
from data.images import datasets
from data.views import views
from densities import Mixture
from experiments.metrics import (
    accuracy,
    apply,
    digit_net,
    frechet,
    inception_features,
    relative_sse,
    sample_codes,
)
from training.paired import contrast


def model(name, kind, activation="relu"):
    size, c, p, d, hidden, w = {
        "mnist": (28, 1, 7, (24, 12, 4), 256, 40),
        "cifar100": (32, 3, 8, (96, 48, 16), 512, 88),
        "tiny": (64, 3, 16, (192, 64, 16), 512, 128),
    }[name]
    if kind == "ae":
        return TransformerAE(size, c, p, d[-1], w, activation)
    return TokenBENDER(size, c, p, d, hidden)


def train(net, x, epochs):
    torch.manual_seed(123)
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
    bs = 256
    n = len(x) // bs
    scale = x.var(0).mean()
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.001, total_steps=epochs * n, pct_start=0.1
    )
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(len(x), device="cuda")[: n * bs].split(bs):
            u, v = views(x[i])
            opt.zero_grad(set_to_none=True)
            z, r = net(torch.cat([u, v]).flatten(1), bs)
            error = (u.flatten(1) - r).square().mean() / scale
            loss = error + 0.02 * contrast(z, whiten=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            schedule.step()
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}, last batch loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def sample(net, x, v, y, z, r, updates, out):
    if x.size(1) == 1:
        f = digit_net(x, y, out.parent / "token_digits.pt")[:-1]

        def features(u):
            return apply(f, u)

        codes = Mixture(z, 32, steps=10).sample(
            len(v), torch.Generator(device="cuda").manual_seed(416)
        )
    else:
        features = inception_features()
        bank = torch.cat([z, apply(lambda u: net.encode(u.flip(3).flatten(1)), x)])
        codes = sample_codes(bank, updates, len(v))
    draws = apply(net.decode, codes).view_as(v).clamp(0, 1)
    real = features(v)
    return (
        draws[:60].cpu(),
        frechet(real, features(r.clamp(0, 1))),
        frechet(real, features(draws)),
    )


def run(a, p):
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(12)
    x, v, y, t = datasets(a.data)
    net = model(a.data, a.model, "gelu" if a.legacy_gelu else "relu").cuda()
    if a.model == "token":
        net.initialize(x[:4096])
    train(net, x, a.epochs)
    net.eval()
    with torch.no_grad():
        z, q = (apply(net.encode, u.flatten(1)) for u in (x, v))
        r = apply(net.decode, q).view_as(v)
        score = {
            "data": a.data,
            "model": a.model,
            "epochs": a.epochs,
            "n": len(v),
            "params": sum(p.numel() for p in net.parameters()),
            "error": relative_sse(r, v),
            "knn": accuracy(z, q, y, t),
        }
        ckpt = {
            "state": net.state_dict(),
            "input": v[:10].cpu(),
            "reconstruction": r[:10].cpu(),
        }
        if a.updates:
            ckpt["draws"], score["reconstruction_fd"], score["sample_fd"] = sample(
                net, x, v, y, z, r, a.updates, a.out
            )
            score["sampler"] = (
                "32-component GMM"
                if a.data == "mnist"
                else f"flow, {a.updates} updates"
            )
    torch.save(ckpt, a.out.with_suffix(".pt"))
    a.out.with_suffix(".json").write_text(json.dumps(score, indent=2) + "\n")
    print(score)


def configure(p, kind="token"):
    p.add_argument("data", choices=["mnist", "cifar100", "tiny"])
    p.set_defaults(model=kind)
    p.add_argument("--legacy-gelu", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--updates", type=int, default=5000)
