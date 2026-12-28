"""Reproduce the 20-epoch token pilots on validation data. Requires CUDA.

    ./run.sh token_experiment.py mnist token --out results/mnist-token
    ./run.sh token_experiment.py mnist ae --out results/mnist-ae

Use cifar100 or tiny for the color pilots. They use pytorch-fid for image
evaluation. Tiny ImageNet needs Pillow and tiny-imagenet-200 under data.HOME.
The checkpoint also includes the first ten inputs and reconstructions and
sixty unconditional samples. --updates 0 skips sampling and image distances.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import data
from densities import Mixture
from densities.flow import draw, learn
from evaluate import digit_net, frechet
from experiment import accuracy, apply, crop, dataset, jitter, randomview, translate
from paired import contrast
from token_bender import TokenBENDER


def tiny_split(root):
    """Shuffle 100k train images, reserve 10k, keep last copy of any duplicate.

    Include the official validation set in duplicate detection. Leave it out
    of the two splits used by this pilot.
    """
    from PIL import Image

    ids = {w: i for i, w in enumerate(sorted((root / "wnids.txt").read_text().split()))}
    train = sorted((root / "train").glob("*/images/*.JPEG"))
    held = sorted((root / "val/images").glob("*.JPEG"))
    if len(train) != 100000 or len(held) != 10000:
        raise ValueError(f"Expected the complete Tiny ImageNet release in {root}")
    train = [train[i] for i in np.random.default_rng(0).permutation(len(train))]
    labels = np.array([ids[p.parent.parent.name] for p in train])
    rgb = np.empty((len(train), 64, 64, 3), dtype=np.uint8)
    last = {}
    for i, path in enumerate(train + held):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        last[hashlib.sha256(pixels).digest()] = i
        if i < len(train):
            rgb[i] = pixels
    indices = np.array(sorted(i for i in last.values() if i < len(train)))
    return rgb, labels, indices


def load(name):
    if name == "tiny":
        rgb, labels, ids = tiny_split(Path(data.HOME) / "tiny-imagenet-200")
        count = int((ids < 90000).sum())
        x = (
            torch.from_numpy(rgb[ids]).permute(0, 3, 1, 2).contiguous().cuda().float()
            / 255
        )
        y = torch.from_numpy(labels[ids]).cuda()
        return x[:count], x[count:], y[:count], y[count:]
    (x, v, _), (y, t, _), c = dataset(name)
    x, v = (u.view(-1, c, 32, 32) for u in (x, v))
    if name == "mnist":
        x, v = (u[:, :, 2:-2, 2:-2].contiguous() for u in (x, v))
    return x, v, y, t


def patches(x, p):
    b, c, h, _ = x.shape
    return (
        x.view(b, c, h // p, p, h // p, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, -1, c * p * p)
    )


class TransformerAE(nn.Module):
    """Three pre-normalized transformer blocks per side, one code per patch."""

    def __init__(self, size, channels, patch, d, w, activation="relu"):
        super().__init__()
        n = size // patch
        self.shape = (channels, size, patch, n)
        k = channels * patch**2
        self.locate = nn.Parameter(torch.randn(2, n * n, w) * 0.02)
        self.enc = nn.Linear(k, w)
        self.dec = nn.Linear(d, w)

        def body(output):
            return nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        w,
                        4,
                        dim_feedforward=2 * w,
                        dropout=0.0,
                        activation=activation,
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(3)
                ],
                nn.LayerNorm(w),
                nn.Linear(w, output),
            )

        self.to_codes = body(d)
        self.to_values = body(k)

    def encode(self, x):
        c, s, p, _n = self.shape
        u = patches(x.reshape(-1, c, s, s), p)
        return self.to_codes(self.enc(u * 4 - 2) + self.locate[0]).flatten(1)

    def decode(self, z):
        c, _s, p, n = self.shape
        u = self.to_values(self.dec(z.view(len(z), n * n, -1)) + self.locate[1])
        return (
            u.view(-1, n, n, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(len(z), -1) + 2
        ) / 4

    def forward(self, x, count=None):
        z = self.encode(x)
        return z, self.decode(z[:count])


def model(name, kind, activation="relu"):
    size, c, p, d, hidden, w = {
        "mnist": (28, 1, 7, (24, 12, 4), 256, 40),
        "cifar100": (32, 3, 8, (96, 48, 16), 512, 88),
        "tiny": (64, 3, 16, (192, 64, 16), 512, 128),
    }[name]
    if kind == "ae":
        return TransformerAE(size, c, p, d[-1], w, activation)
    return TokenBENDER(size, c, p, d, hidden)


def views(x):
    if x.shape[1] == 1:
        return translate(x), translate(x)
    u = 4 * x.float() - 2
    return (translate(randomview(u)) + 2) / 4, (jitter(crop(u, 0.38)) + 2) / 4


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
        from pytorch_fid.inception import InceptionV3

        f = InceptionV3([3]).eval().to("cuda", memory_format=torch.channels_last)

        def features(u):
            return torch.cat(
                [
                    f(b.contiguous(memory_format=torch.channels_last))[0].flatten(1)
                    for b in u.split(128)
                ]
            )

        bank = torch.cat([z, apply(lambda u: net.encode(u.flip(3).flatten(1)), x)])
        with torch.enable_grad():
            flow = learn(bank, updates)
        codes = draw(*flow, len(v), 416)
    draws = apply(net.decode, codes).view_as(v).clamp(0, 1)
    real = features(v)
    return (
        draws[:60].cpu(),
        frechet(real, features(r.clamp(0, 1))),
        frechet(real, features(draws)),
    )


def main(a):
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(12)
    x, v, y, t = load(a.data)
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
            "error": float((r - v).square().sum() / (v - v.mean(0)).square().sum()),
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", choices=["mnist", "cifar100", "tiny"])
    p.add_argument("model", choices=["token", "ae"])
    p.add_argument("--legacy-gelu", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--updates", type=int, default=5000)
    main(p.parse_args())
