"""Gradient-fitted source bends. Amortized initial coordinates followed by a decoder-derived likelihood step."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from baselines import comparison, vision
from blocks.evidence import correct, prepare_decoder
from experiment import accuracy, apply
from vision_experiment import channels, datasets, score, train


def networks(arch, condition_only=False):
    if arch == "cnn" and condition_only:
        raise ValueError("Conditioning only applies to attention")
    mod = vision if arch == "vit" else comparison
    proposal = mod.Encoder(32)
    decoder = prepare_decoder(mod.Decoder(32))
    for model in [proposal, decoder]:
        for layer in model.modules():
            if isinstance(layer, vision.Block):
                layer.condition_only = condition_only
    return proposal, decoder


@torch.no_grad()
def calibrate(module, data):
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
def clean_moments(enc, dec, x):
    """Estimate the two decoder input distributions, then use one shared decoder."""
    images = 4 * x[:4096] - 2
    calibrate(enc, images)
    z = apply(lambda u: enc(u)[0], images)
    pre = calibrate(copy.deepcopy(dec), z)
    updated = torch.cat(
        [
            correct(pre, a, b)
            for a, b in zip(z.split(256), images.split(256), strict=True)
        ]
    )
    calibrate(dec, updated)


@torch.no_grad()
def diagnostics(enc, dec, x, v, y, t):
    def one(im):
        u = im * 4 - 2
        q = enc(u)[0]
        return torch.cat([q, correct(dec, q, u)], 1)

    z, q = apply(one, x), apply(one, v)
    results = {}
    for name, b, c in zip(["initial", "corrected"], z.chunk(2, 1), q.chunk(2, 1)):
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


def run(a):
    x, v, y, t = datasets("cifar100", a.test)
    torch.manual_seed(a.seed)
    enc, dec = map(channels, networks(a.arch, a.condition_only))
    params = sum(p.numel() for m in [enc, dec] for p in m.parameters())
    print(a, params, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if a.score:
        state = torch.load(
            a.out.with_suffix(".pt"), weights_only=True, map_location="cpu"
        )
        if (
            state.get("arch") != a.arch
            or state.get("condition_only", False) != a.condition_only
            or not state.get("correction")
        ):
            raise ValueError(
                "Specify the same model and attention settings used to train this checkpoint"
            )
        enc.load_state_dict(state["enc"])
        dec.load_state_dict(state["dec"])
    else:
        train(a, x, enc, dec, correction=correct)
    print("seconds", time.monotonic() - start, flush=True)
    enc.eval()
    dec.eval()
    if a.clean_moments:
        clean_moments(enc, dec, x)
        a.out = a.out.with_name(a.out.name + "-clean")
    d = diagnostics(enc, dec, x, v, y, t)
    print(d, flush=True)
    tag = str(a.out) + ("-test" if a.test else "-validation")
    Path(tag + "-diagnostics.json").write_text(
        json.dumps(
            {"params": params, "args": vars(a), "diagnostics": d}, indent=2, default=str
        )
        + "\n"
    )
    score(a, enc, dec, x, v, y, t, correction=correct)
    print(
        "total",
        time.monotonic() - start,
        torch.cuda.max_memory_reserved() / 2**20,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=["cnn", "vit"])
    p.add_argument("--condition-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--updates", type=int, default=5000)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument(
        "--clean-moments",
        action="store_true",
        help="Re-estimate BN buffers on 4096 training examples for scoring",
    )
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if a.test and not a.score:
        p.error("--test requires --score")
    a.lr = a.lr or (0.001 if a.arch == "vit" else 0.002)
    run(a)
