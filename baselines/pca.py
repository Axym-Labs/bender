"""Frozen PCA controls on the same splits and with the same readout as BENDER."""

import json
from pathlib import Path

import torch

from bender import BENDER, Config
from data import dataset
from experiments.metrics import accuracy, apply, relative_sse
from experiments.stack import initialize, layout


def principal_axes(x, d):
    return torch.linalg.eigh(torch.cov(x.T.double())).eigenvectors[:, -d:]


def pca_error(x, query, d):
    axes = principal_axes(x, d)
    u = (query - x.mean(0)).double()
    return relative_sse(u @ axes @ axes.T, u)


@torch.no_grad()
def measure(name, test):
    (x, v, t), (y, u, z), c = dataset(name)
    if test:
        v, u = t, z
    scores = {}

    def add(key, train, query, r):
        scores[key] = {
            "knn": accuracy(train, query, y, u),
            "error": relative_sse(r, v),
            "clipped_error": relative_sse(r.clamp(0, 1), v),
        }

    mu = x.mean(0)
    w = principal_axes(x, 256).float()
    a, b = (x - mu) @ w, (v - mu) @ w
    add("pca", a, b, b @ w.T + mu)
    for wide in (False, True):
        net = BENDER.known(Config(c, 32, latent=256), initialize(x, layout(c, wide)))
        a, b = apply(net.encode, x), apply(net.encode, v)
        add("wide" if wide else "compact", a, b, apply(net.decode, b))
    return scores


def configure(p):
    p.add_argument("data", nargs="?", choices=["mnist", "cifar100"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", action="store_true")


def run(args, p):
    scores = {
        name: measure(name, args.test)
        for name in ([args.data] if args.data else ("mnist", "cifar100"))
    }
    print(scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
