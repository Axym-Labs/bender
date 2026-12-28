"""Frozen PCA controls on the same splits and with the same readout as BENDER."""

import argparse
import json
from pathlib import Path

import torch

from bender import BENDER, Config
from experiment import accuracy, apply, dataset, initialize, layout


@torch.no_grad()
def measure(name, test):
    (x, v, t), (y, u, z), c = dataset(name)
    if test:
        v, u = t, z
    scores = {}

    def add(key, train, query, r):
        scores[key] = {
            "knn": accuracy(train, query, y, u),
            "error": float((r - v).square().sum() / (v - v.mean(0)).square().sum()),
            "clipped_error": float(
                (r.clamp(0, 1) - v).square().sum() / (v - v.mean(0)).square().sum()
            ),
        }

    mu = x.mean(0)
    w = torch.linalg.eigh(torch.cov(x.T.double())).eigenvectors[:, -256:].float()
    a, b = (x - mu) @ w, (v - mu) @ w
    add("pca", a, b, b @ w.T + mu)
    for wide in (False, True):
        net = BENDER.known(Config(c, 32, latent=256), initialize(x, layout(c, wide)))
        a, b = apply(net.encode, x), apply(net.encode, v)
        add("wide" if wide else "compact", a, b, apply(net.decode, b))
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    scores = {name: measure(name, args.test) for name in ("mnist", "cifar100")}
    print(scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
