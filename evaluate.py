"""Metrics and visualization tensors for the research update. No tuning on test images."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from densities import Mixture
from densities.flow import draw, learn
from experiment import accuracy, apply, dataset, layout, model


def frechet(a, b):
    a, b = a.double(), b.double()
    A, S = torch.cov(a.T), torch.cov(b.T)
    e, V = torch.linalg.eigh(A)
    R = V * e.clamp_min(0).sqrt() @ V.T
    return float(
        (a.mean(0) - b.mean(0)).square().sum()
        + A.trace()
        + S.trace()
        - 2 * torch.linalg.eigvalsh(R @ S @ R).clamp_min(0).sqrt().sum()
    )


def digit_net(x, y, path):
    """A fixed LeNet-like reference descriptor. Labels used only for evaluation."""
    torch.manual_seed(427)
    net = nn.Sequential(
        nn.Conv2d(1, 32, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).cuda()
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=True))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        with torch.enable_grad():
            for _ in range(4):
                for i in torch.randperm(len(x), device="cuda").split(256):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(net(x[i]), y[i]).backward()
                    opt.step()
        torch.save(net.state_dict(), path)
    return net.eval()


def nmi(a, b):
    # Arithmetic-mean normalized mutual information.
    p = (F.one_hot(a).double().T @ F.one_hot(b).double()) / len(a)
    h = lambda t: -torch.special.xlogy(t, t).sum()
    s = h(p.sum(0)) + h(p.sum(1))
    return float(2 * (s - h(p)) / s)


@torch.no_grad()
def mnist(net, x, v, z, q, y, t, score, pics, out):
    d = net.density = Mixture(z, 32, steps=10)
    score["nmi"] = nmi(d.parts(q).argmax(1), t)
    g = torch.Generator(device=x.device).manual_seed(416)
    gen = apply(net.decode, d.sample(len(v), g))
    pics["mixture"] = gen[:32]
    digit = digit_net(
        x.reshape(-1, 1, 32, 32)[:, :, 2:-2, 2:-2], y, out.parent / "digits.pt"
    )

    def features(u):
        return apply(digit[:-1], u.view(-1, 1, 32, 32)[:, :, 2:-2, 2:-2].clamp(0, 1))

    real = features(v)
    score["reference"] = float((digit[-1](real).argmax(1) == t).float().mean())
    score["ref_fd"] = frechet(real, features(x[: len(v)]))
    score["mixture_fd"] = frechet(real, features(gen))
    score["mixture_conf"] = float(digit[-1](features(gen)).softmax(1).amax(1).mean())
    # Fixed out-of-distribution corruption. Permute only the interior.
    ix = torch.randperm(28 * 28, generator=g, device=x.device)
    shuffled = v.reshape(-1, 32, 32).clone()
    shuffled[:, 2:-2, 2:-2] = (
        shuffled[:, 2:-2, 2:-2].reshape(-1, 28 * 28)[:, ix].reshape(-1, 28, 28)
    )
    clean_ll = d.loglik(q)
    other_ll = apply(net.log_density, shuffled.flatten(1)).sort().values
    left = torch.searchsorted(other_ll, clean_ll)
    right = torch.searchsorted(other_ll, clean_ll, right=True)
    score["shuffled_auc"] = float((left + right).double().mean() / (2 * len(q)))
    # Noise and missingness affect only the actual digit canvas.
    u = v[:1024]
    idx = torch.zeros_like(u).view(-1, 32, 32)
    idx[:, 2:-2, 2:-2] = 1
    idx = idx.flatten(1).bool()
    residual = float((apply(net.decode, z[:4096]) - x[:4096]).square().mean())
    score["residual_variance"] = residual
    noisy = u + 0.3 * torch.randn(u.shape, device=u.device, generator=g) * idx
    known = (torch.rand(u.shape, device=u.device, generator=g) > 0.5) | (~idx)
    restored = net.denoise(noisy, 0.3**2 + residual)
    filled = net.fill_in(u, known, variance=residual)
    pics.update(
        noisy=noisy[:32],
        restored=restored[:32],
        masked=(u * known)[:32],
        filled=filled[:32],
    )
    for key, value, mask in [
        ("noise", noisy, idx),
        ("denoise", restored, idx),
        ("missing", u * known, ~known),
        ("fill", filled, ~known),
    ]:
        score[key + "_rmse"] = float((u - value)[mask].square().mean().sqrt())
    return features, real


@torch.no_grad()
def evaluate(a):
    (x, v, test), (y, t, test_y), c = dataset(a.data)
    if a.test:
        v, t = test, test_y
    states = torch.load(a.checkpoint, weights_only=True, map_location="cuda")
    net = model(c, layout(c, a.wide), states)
    z, q = apply(net.encode, x), apply(net.encode, v)
    r = apply(net.decode, q)
    s = {
        "dataset": a.data,
        "n": len(v),
        "test": a.test,
        "wide": a.wide,
        "updates": a.updates,
        "knn": accuracy(z, q, y, t),
        "error": float((r - v).square().sum() / (v - v.mean(0)).square().sum()),
        "clipped_error": float(
            (r.clamp(0, 1) - v).square().sum() / (v - v.mean(0)).square().sum()
        ),
    }
    s["reencode"] = float((apply(net.encode, r) - q).norm() / q.norm())
    pics = {"input": v[:32], "reconstruction": r[:32]}
    print(s, flush=True)
    if c == 1:
        features, real = mnist(net, x, v, z, q, y, t, s, pics, a.out)
        codes = z
    else:
        from pytorch_fid.inception import InceptionV3

        inc = InceptionV3([3]).eval().to("cuda", memory_format=torch.channels_last)

        def features(u):
            return torch.cat(
                [
                    inc(b.contiguous(memory_format=torch.channels_last))[0].flatten(1)
                    for b in u.view(-1, 3, 32, 32).clamp(0, 1).split(128)
                ]
            )

        real = features(v)
        codes = torch.cat(
            [z, apply(net.encode, x.view(-1, c, 32, 32).flip(3).flatten(1))]
        )
    s["reconstruction_fd"] = frechet(real, features(r))
    print(s, flush=True)
    if a.updates:
        with torch.enable_grad():
            flow = learn(codes, a.updates)
        generated = apply(net.decode, draw(*flow, len(v), 416))
        pics["flow"] = generated[:32]
        s["flow_fd"] = frechet(real, features(generated))
    print(s, flush=True)
    a.out.with_suffix(".json").write_text(json.dumps(s, indent=2) + "\n")
    torch.save({k: v.cpu().clone() for k, v in pics.items()}, a.out.with_suffix(".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", choices=["mnist", "cifar100"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--updates", type=int, default=20000)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint.resolve() == args.out.with_suffix(".pt").resolve():
        p.error("Use a separate output stem for evaluation")
    evaluate(args)
