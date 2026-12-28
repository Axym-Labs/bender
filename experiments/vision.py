"""Train and score vision models under one protocol."""

import copy
import json
import math
import time
from pathlib import Path

import torch

from baselines import cnn, layers, vit
from blocks.evidence import correct, prepare_decoder
from data.images import datasets
from data.views import color_views
from experiments.metrics import (
    accuracy,
    apply,
    frechet,
    inception_features,
    relative_sse,
    sample_codes,
)
from training.paired import nce
from training.vision import adversarial_step, capture_step, channels, optimizers


def networks(arch, condition_only=False, *, size=32, solver=False, legacy_gelu=False):
    """Build the same pair for training, evaluation and frozen decoder refinement."""
    if condition_only and arch != "vit":
        raise ValueError("Only a transformer can condition on attention")
    module = {"cnn": cnn, "vit": vit}[arch]
    enc, dec = module.Encoder(size), module.Decoder(size)
    for model in (enc, dec):
        if legacy_gelu:
            layers.legacy_gelu(model)
        if condition_only:
            for layer in model.modules():
                if isinstance(layer, vit.Block):
                    layer.condition_only = True
    if solver:
        prepare_decoder(dec)
    return enc, dec


def load_pair(
    state, arch, condition_only=False, *, size=32, solver=False, legacy_gelu=False
):
    """The attention path and activation change predictions without changing weight shapes."""
    if (
        state.get("arch", arch) != arch
        or state.get("condition_only", False) != condition_only
        or state.get("correction", False) != solver
    ):
        raise ValueError(
            "Choose the architecture and solver used to train this checkpoint"
        )
    activation = state.get("activation", "gelu")
    if legacy_gelu and activation != "gelu":
        raise ValueError("Checkpoint uses ReLU. Omit --legacy-gelu.")
    enc, dec = networks(
        arch, condition_only, size=size, solver=solver, legacy_gelu=activation == "gelu"
    )
    enc.load_state_dict(state["enc"])
    dec.load_state_dict(state["dec"])
    return enc, dec


@torch.no_grad()
def refresh_moments(module, data):
    """Refresh running moments at fixed weights, on training inputs only."""
    saved = {}
    module.eval()
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            saved[m] = m.momentum
            m.reset_running_stats()
            m.train()
            m.momentum = None
    for b in data.split(256):
        module(b)
    for m, momentum in saved.items():
        m.momentum = momentum
    return module.eval()


@torch.no_grad()
def clean_moments(enc, dec, x, *, solver=True):
    """Estimate the two decoder input distributions, then use one shared decoder."""
    images = 4 * x[:4096] - 2
    refresh_moments(enc, images)
    z = apply(lambda u: enc(u)[0], images)
    if not solver:
        refresh_moments(dec, z)
        return
    pre = refresh_moments(copy.deepcopy(dec), z)
    updated = apply(lambda a, b: correct(pre, a, b), z, images)
    refresh_moments(dec, updated)


@torch.no_grad()
def diagnostics(enc, dec, x, v, y, t):
    def one(im):
        u = im * 4 - 2
        q = enc(u)[0]
        return torch.cat([q, correct(dec, q, u)], 1)

    z, q = apply(one, x), apply(one, v)
    results = {}
    for name, b, c in zip(
        ["initial", "corrected"], z.chunk(2, 1), q.chunk(2, 1), strict=True
    ):
        r = apply(dec, c)
        res = (r - (v * 4 - 2)).square().flatten(1).sum(1)
        if name == "initial":
            before = res
        results[name] = {
            "knn": accuracy(b, c, y, t),
            "error": float(res.sum() / (16 * (v - v.mean(0)).square().sum())),
            "global_knn": accuracy(b[:, :224], c[:, :224], y, t),
        }
    results["improved_fraction"] = float((res < before).float().mean())
    results["relative_update"] = float(
        (q[:, 256:] - q[:, :256]).norm() / q[:, :256].norm()
    )
    results["relative_update_by_group"] = [
        float((q[:, 256 + i : 256 + j] - q[:, i:j]).norm() / q[:, i:j].norm())
        for i, j in [(0, 224), (224, 256)]
    ]
    return results


def train(a, x, enc, dec, *, correction=None):
    x = x.contiguous(memory_format=torch.channels_last).bfloat16()
    pooled_only = a.pooled_only or a.legacy_gelu
    head = channels(layers.Heads(enc, pooled_only=pooled_only))
    if a.legacy_gelu:
        layers.legacy_gelu(head)
    critic = channels(layers.Disc(x.size(-1)))
    lr = torch.tensor(a.lr * 0.05, device="cuda")
    dlr = torch.tensor(0.0004 * 0.05, device="cuda")
    adv = torch.tensor(0.0, device="cuda")
    opt, dopt = optimizers(
        [*enc.parameters(), *head.parameters(), *dec.parameters()], critic, lr, dlr
    )
    n = a.batch
    ids = torch.arange(n, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        q = x.index_select(0, ids).float() * 4 - 2
        u, v = color_views(q)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images = torch.cat([u, v]).contiguous(memory_format=torch.channels_last)
            z, _ = enc(images)
            if correction is not None:
                z = correction(dec, z, images)
            p = head(z)
            pred = dec(z[:n])
        dl, gl = adversarial_step(critic, dopt, u, pred)
        rec = (pred - u).abs().mean()
        pair = nce(p, 0.15)
        loss = rec + 0.32 * pair + adv * gl
        loss.backward()
        opt.step()
        return torch.stack([rec, pair, dl, gl]).detach()

    def warmup():
        ids.copy_(torch.randint(len(x), (n,), device="cuda"))

    graph, log = capture_step(step, warmup=warmup)
    iters = len(x) // n
    for ep in range(1, a.epochs + 1):
        tot = torch.zeros_like(log)
        for j, idx in enumerate(
            torch.randperm(len(x), device="cuda")[: iters * n].split(n)
        ):
            t = ((ep - 1) * iters + j) / (a.epochs * iters)
            rate = min(1.0, 0.05 + t * 10) * (
                0.1 + 0.9 * math.cos(t * math.pi / 2) ** 2
            )
            lr.fill_(a.lr * rate)
            dlr.fill_(0.0004 * max(0.3, rate))
            adv.fill_(0.04 * max(0.0, min(1.0, (t - 0.12) * 4)))
            ids.copy_(idx)
            graph.replay()
            tot.add_(log)
        print(ep, (tot / iters).tolist(), flush=True)
        if not torch.isfinite(tot).all():
            raise ValueError("Nonfinite loss")
        if ep == a.epochs or ep % 10 == 0:
            torch.save(
                {
                    "enc": enc.state_dict(),
                    "dec": dec.state_dict(),
                    "epochs": ep,
                    "arch": a.arch,
                    "condition_only": a.condition_only,
                    "correction": correction is not None,
                    "pooled_only": pooled_only,
                    "data": a.data,
                    "activation": "gelu" if a.legacy_gelu else "relu",
                },
                a.out.with_suffix(".pt"),
            )


@torch.no_grad()
def score(a, enc, dec, x, v, y, t, *, correction=None):
    from PIL import Image

    features = inception_features()

    def encode(b):
        u = b.float() * 4 - 2
        z = enc(u)[0]
        return z if correction is None else correction(dec, z, u)

    def decode(z):
        return ((dec(z) + 2) / 4).clamp(0, 1)

    z, q = apply(encode, x), apply(encode, v)
    r = apply(decode, q)
    real = features(v)
    stats = {
        "n": len(v),
        "knn": accuracy(z, q, y, t),
        "error": relative_sse(r, v),
        "rfid": frechet(real, features(r)),
    }
    codes = torch.cat([z, apply(lambda b: encode(b.flip(3)), x)])
    g = apply(decode, sample_codes(codes, a.updates, len(v)))
    stats.update(fid=frechet(real, features(g)), updates=a.updates)
    print(stats)
    prefix = str(a.out) + ("-test" if a.test else "-validation")
    Path(prefix + ".json").write_text(json.dumps(stats, indent=2) + "\n")
    grid = torch.cat([v[:10], r[:10], g[:60]])
    size = v.size(-1)
    pixels = (
        grid.view(8, 10, 3, size, size)
        .permute(0, 3, 1, 4, 2)
        .reshape(8 * size, 10 * size, 3)
    )
    Image.fromarray((pixels * 255).round().byte().cpu().numpy()).save(prefix + ".png")


def configure(p, arch=None):
    p.add_argument("data", nargs="?", default="cifar100", choices=["cifar100", "tiny"])
    if arch is None:
        p.add_argument(
            "--arch",
            default="conditioned",
            choices=["conditioned", "vit", "cnn"],
            help="Direct ViT and CNN here are projection controls.",
        )
        p.add_argument(
            "--solver",
            action="store_true",
            help="Include the decoder likelihood correction.",
        )
    else:
        p.set_defaults(arch=arch, solver=False)
    p.add_argument("--out", type=Path, required=True, help="Checkpoint stem")
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--epochs", type=int, help="30 on CIFAR-100, 50 on Tiny ImageNet")
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--updates",
        type=int,
        help="Flow steps, 5000 on CIFAR-100 and 20000 on Tiny ImageNet",
    )
    p.add_argument(
        "--legacy-gelu",
        action="store_true",
        help="Historical GELU activations and pooled head",
    )
    p.add_argument(
        "--pooled-only",
        action="store_true",
        help="Contrast only the 224 pooled coordinates",
    )
    p.add_argument(
        "--clean-moments",
        action="store_true",
        help="Refresh normalization on 4096 training examples before scoring",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--score",
        action="store_true",
        help="Score an existing checkpoint, skipping training",
    )
    mode.add_argument(
        "--train-only", action="store_true", help="Save weights without scoring"
    )
    p.add_argument(
        "--test", action="store_true", help="Use the held-out test data with --score"
    )


def resolve_options(a, p):
    """Normalize model selection and use one training budget per dataset."""
    if a.test and not a.score:
        p.error("--test requires --score")
    if a.train_only and a.clean_moments:
        p.error("--clean-moments applies during scoring")
    if a.arch in ("vit", "cnn") and not a.solver and not a.baseline:
        p.error(
            "Use baseline vit or baseline cnn for an ordinary autoencoder, or add --solver."
        )
    a.condition_only = a.arch == "conditioned"
    if a.condition_only:
        a.arch = "vit"
    if a.lr is None:
        a.lr = 0.001 if a.arch == "vit" else 0.002
    a.epochs = (
        a.epochs if a.epochs is not None else (30 if a.data == "cifar100" else 50)
    )
    a.updates = (
        a.updates
        if a.updates is not None
        else (5000 if a.data == "cifar100" else 20000)
    )
    if min(a.epochs, a.batch, a.updates, a.lr) <= 0:
        p.error("Epochs, batch size, learning rate and flow updates must be positive.")
    a.pooled_only = a.pooled_only or a.legacy_gelu


def run(a, p):
    resolve_options(a, p)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    size = 32 if a.data == "cifar100" else 64
    torch.manual_seed(a.seed)
    if a.score:
        state = torch.load(
            a.out.with_suffix(".pt"), map_location="cpu", weights_only=True
        )
        if state.get("data", a.data) != a.data:
            p.error("Select the dataset used to train the checkpoint.")
        try:
            pair = load_pair(
                state,
                a.arch,
                a.condition_only,
                size=size,
                solver=a.solver,
                legacy_gelu=a.legacy_gelu,
            )
        except ValueError as exc:
            p.error(str(exc))
        a.epochs = state.get("epochs")
        a.pooled_only = state.get("pooled_only", True)
        a.legacy_gelu = state.get("activation", "gelu") == "gelu"
    else:
        pair = networks(
            a.arch,
            a.condition_only,
            size=size,
            solver=a.solver,
            legacy_gelu=a.legacy_gelu,
        )
    x, v, y, t = datasets(a.data, a.test)
    enc, dec = map(channels, pair)
    params = sum(p.numel() for m in pair for p in m.parameters())
    print(a, params, flush=True)
    correction = correct if a.solver else None
    if not a.score:
        start = time.monotonic()
        train(a, x, enc, dec, correction=correction)
        print("training seconds", time.monotonic() - start, flush=True)
        if a.train_only:
            return
    enc.eval()
    dec.eval()
    if a.clean_moments:
        clean_moments(enc, dec, x, solver=a.solver)
        a.out = a.out.with_name(a.out.name + "-clean")
    info = diagnostics(enc, dec, x, v, y, t) if a.solver else {}
    tag = str(a.out) + ("-test" if a.test else "-validation")
    Path(tag + "-diagnostics.json").write_text(
        json.dumps(
            {"params": params, "args": vars(a), "diagnostics": info},
            indent=2,
            default=str,
        )
        + "\n"
    )
    score(a, enc, dec, x, v, y, t, correction=correction)
