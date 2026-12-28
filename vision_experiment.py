"""Image generation and representation benchmarks, using the same loss for both models.

    ./run.sh vision_experiment.py cifar100 vit --out outputs/cifar-vit
    ./run.sh vision_experiment.py cifar100 vit --out outputs/cifar-vit --score --test

Change vit to cnn for the residual CNN. Use tiny for the native 64x64 release.
CUDA, bfloat16, Pillow and pytorch-fid are required for full evaluation.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import data
from baselines import comparison, vision
from densities.flow import draw, learn
from evaluate import frechet
from experiment import accuracy, apply, crop, dataset, jitter, randomview, translate
from paired import nce
from token_experiment import load


def datasets(name, test):
    if not test:
        return load(name)
    if name == "cifar100":
        (x, _, v), (y, _, t), _ = dataset(name)
        return x.view(-1, 3, 32, 32), v.view(-1, 3, 32, 32), y, t
    # The official Tiny validation set is held out until final evaluation.
    x, _, y, _ = load(name)
    root = Path(data.HOME) / "tiny-imagenet-200"
    classes = {
        w: i for i, w in enumerate(sorted((root / "wnids.txt").read_text().split()))
    }
    ann = {
        a: classes[b]
        for a, b, *_ in (
            r.split()
            for r in (root / "val/val_annotations.txt").read_text().splitlines()
        )
    }
    paths = sorted((root / "val/images").glob("*.JPEG"))

    def read(path):
        with Image.open(path) as im:
            return np.array(im.convert("RGB"))

    v = (
        torch.as_tensor(np.stack([read(p) for p in paths]), device="cuda")
        .permute(0, 3, 1, 2)
        .float()
        / 255.0
    )
    t = torch.tensor([ann[p.name] for p in paths], device="cuda")
    return x, v, y, t


def channels(m):
    return m.to("cuda", memory_format=torch.channels_last)


def source_regression(encoder, generated, source):
    """Fit the recognition network to simulated pairs from a fixed generator."""
    # Use batch statistics without moving the real-data inference buffers.
    layers = [
        m
        for m in encoder.modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
        and m.track_running_stats
    ]
    try:
        for m in layers:
            m.track_running_stats = False
        estimated = encoder(generated.detach())[0]
    finally:
        for m in layers:
            m.track_running_stats = True
    return 0.5 * (estimated.float() - source.detach()).square().mean()


def train(a, x, enc, dec, *, correction=None):
    x = x.contiguous(memory_format=torch.channels_last).bfloat16()
    pooled_only = getattr(a, "pooled_only", False) or getattr(a, "legacy_gelu", False)
    head = channels(comparison.Heads(enc, pooled_only=pooled_only))
    if getattr(a, "legacy_gelu", False):
        comparison.legacy_gelu(head)
    critic = channels(comparison.Disc(x.size(-1)))
    lr = torch.tensor(a.lr * 0.05, device="cuda")
    dlr = torch.tensor(0.0004 * 0.05, device="cuda")
    adv = torch.tensor(0.0, device="cuda")
    opt = torch.optim.AdamW(
        [*enc.parameters(), *head.parameters(), *dec.parameters()],
        lr=lr,
        weight_decay=0.03,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
    )
    dopt = torch.optim.Adam(
        critic.parameters(), lr=dlr, betas=(0.0, 0.99), fused=True, capturable=True
    )
    n = a.batch
    ids = torch.arange(n, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        q = x.index_select(0, ids).float() * 4 - 2
        u = translate(randomview(q))
        v = jitter(crop(q, 0.38))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images = torch.cat([u, v]).contiguous(memory_format=torch.channels_last)
            z, _ = enc(images)
            if correction is not None:
                z = correction(dec, z, images)
            p = head(z)
            pred = dec(z[:n])
            calibration = (
                source_regression(enc, pred, z[:n])
                if getattr(a, "source_regression", False)
                else 0.0
            )
            dopt.zero_grad(set_to_none=True)
            logits = critic(
                torch.cat([u, pred.detach()]).contiguous(
                    memory_format=torch.channels_last
                )
            )
            real, fake = logits.chunk(2)
            dl = (
                F.softplus(-real).mean()
                + F.softplus(fake).mean()
                + 0.01 * logits.square().mean()
            )
        dl.backward()
        dopt.step()
        critic.requires_grad_(False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gl = F.softplus(-critic(pred)).mean()
        critic.requires_grad_(True)
        rec = (pred - u).abs().mean()
        pair = nce(p, 0.15)
        loss = rec + 0.32 * pair + adv * gl + calibration
        loss.backward()
        opt.step()
        return torch.stack([rec, pair, dl, gl]).detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            ids.copy_(torch.randint(len(x), (n,), device="cuda"))
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        log = step()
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
                    "arch": getattr(a, "arch", "vit"),
                    "condition_only": getattr(a, "condition_only", False),
                    "correction": correction is not None,
                    "pooled_only": pooled_only,
                    "source_regression": getattr(a, "source_regression", False),
                    "activation": "gelu"
                    if getattr(a, "legacy_gelu", False)
                    else "relu",
                },
                a.out.with_suffix(".pt"),
            )


@torch.no_grad()
def score(a, enc, dec, x, v, y, t, *, correction=None):
    from pytorch_fid.inception import InceptionV3

    inc = channels(InceptionV3([3]).eval())

    def features(u):
        return torch.cat(
            [
                inc(b.contiguous(memory_format=torch.channels_last))[0].flatten(1)
                for b in u.split(128)
            ]
        )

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
        "error": float((r - v).square().sum() / (v - v.mean(0)).square().sum()),
        "rfid": frechet(real, features(r)),
    }
    codes = torch.cat([z, apply(lambda b: encode(b.flip(3)), x)])
    with torch.enable_grad():
        flow = learn(codes, a.updates)
    g = apply(decode, draw(*flow, len(v), 416))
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", choices=["cifar100", "tiny"])
    p.add_argument("arch", choices=["vit", "cnn"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument(
        "--legacy-gelu",
        action="store_true",
        help="Reproduce GELU and the historical pooled head",
    )
    p.add_argument("--pooled-only", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test and not a.score:
        p.error("--test requires --score")
    a.lr = a.lr or (0.001 if a.arch == "vit" else 0.002)
    a.epochs = a.epochs or (100 if a.data == "cifar100" else 50)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    x, v, y, t = datasets(a.data, a.test)
    torch.manual_seed(a.seed)
    arch = vision if a.arch == "vit" else comparison
    enc, dec = channels(arch.Encoder(x.size(-1))), channels(arch.Decoder(x.size(-1)))
    if a.score:
        state = torch.load(
            a.out.with_suffix(".pt"), map_location="cpu", weights_only=True
        )
        if state.get("correction") or state.get("condition_only"):
            raise ValueError("Use evidence_experiment.py to evaluate a corrected model")
        if a.legacy_gelu or state.get("activation", "gelu") == "gelu":
            comparison.legacy_gelu(enc)
            comparison.legacy_gelu(dec)
        enc.load_state_dict(state["enc"])
        dec.load_state_dict(state["dec"])
        score(a, enc.eval(), dec.eval(), x, v, y, t)
    else:
        if a.legacy_gelu:
            comparison.legacy_gelu(enc)
            comparison.legacy_gelu(dec)
        train(a, x, enc, dec)
