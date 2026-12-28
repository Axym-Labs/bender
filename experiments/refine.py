"""Optional Tiny ImageNet decoder refinement. The encoder and code distribution stay fixed.

By default use only pixels and a new critic. --alex adds a feature loss from
a supervised ImageNet classifier, which changes the supervision of the system.
"""

import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from baselines.layers import Disc
from data.images import datasets
from experiments.metrics import apply
from experiments.vision import load_pair
from training.vision import adversarial_step, capture_step, channels, optimizers


def refine(x, enc, dec, a):
    enc.eval().requires_grad_(False)
    with torch.no_grad():

        def encode(t):
            return enc(t * 4 - 2)[0]

        z = torch.cat([apply(encode, x), apply(lambda t: encode(t.flip(3)), x)])
    x = (x * 255).round().byte()
    if a.alex:
        from torchvision.models import AlexNet_Weights, alexnet

        alex = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
        alex = channels(alex.features[:12].eval()).requires_grad_(False)
        avg = x.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[
            None, :, None, None
        ]
        std = x.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[
            None, :, None, None
        ]

        def perceptual(p, t):
            h = ((torch.cat([p, t]) * 0.25 + 0.5) - avg) / std
            h = F.interpolate(
                h, size=96, mode="bilinear", align_corners=False
            ).contiguous(memory_format=torch.channels_last)
            terms = []
            for j, layer in enumerate(alex):
                h = layer(h)
                if j in [1, 4, 7, 9, 11]:
                    left, right = h.float().chunk(2)
                    terms.append((1 - F.cosine_similarity(left, right, 1)).mean())
            return torch.stack(terms).mean()

    torch.manual_seed(34)
    bs = a.batch
    critic = channels(Disc(64))
    ids = torch.arange(bs, device="cuda")
    lr = torch.tensor(1e-5, device="cuda")
    dlr = torch.tensor(1e-5, device="cuda")
    adv = torch.tensor(0.0, device="cuda")
    opt, dopt = optimizers(dec.parameters(), critic, lr, dlr)

    def step():
        opt.zero_grad(set_to_none=True)
        target = x.index_select(0, ids % len(x)).float() * (4 / 255) - 2
        target = torch.where(
            (ids >= len(x))[:, None, None, None], target.flip(3), target
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = dec(z[ids])
        dl, gl = adversarial_step(critic, dopt, target, pred)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            perc = perceptual(pred, target) if a.alex else gl.new_zeros(())
        rec = (pred - target).abs().mean()
        loss = rec + adv * gl + 0.6 * perc
        loss.backward()
        opt.step()
        return torch.stack([rec, dl, gl, perc]).detach()

    with torch.enable_grad():
        dec.train()
        graph, vals = capture_step(step)
        n = len(x) // bs
        start = time.monotonic()
        for epoch in range(1, a.epochs + 1):
            tot = torch.zeros_like(vals)
            for i in range(n):
                t = ((epoch - 1) * n + i) / (n * a.epochs)
                rate = min(1.0, 0.04 + 12 * t) * (
                    0.12 + 0.88 * math.cos(math.pi * t / 2) ** 2
                )
                lr.fill_(0.00025 * rate)
                dlr.fill_(0.0004 * max(0.3, rate))
                adv.fill_(0.065 * max(0.0, min(1.0, t * 5)))
                ids.copy_(torch.randint(len(z), (bs,), device="cuda"))
                graph.replay()
                tot.add_(vals)
            if epoch in [1, 5, a.epochs] or epoch % 10 == 0:
                print(epoch, (tot / n).tolist(), time.monotonic() - start, flush=True)
                if not torch.isfinite(tot).all():
                    raise ValueError("Nonfinite loss")


def configure(parser):
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--legacy-gelu", action="store_true")
    parser.add_argument("--alex", action="store_true")


def run(args, parser):
    file = args.out.with_suffix(".pt")
    if file.resolve() == args.checkpoint.resolve():
        parser.error("Choose a separate output stem for the refined decoder.")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    enc, dec = map(
        channels, load_pair(state, "vit", size=64, legacy_gelu=args.legacy_gelu)
    )
    refine(datasets("tiny")[0], enc, dec, args)
    file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "enc": enc.state_dict(),
            "dec": dec.state_dict(),
            "activation": "gelu"
            if args.legacy_gelu
            else state.get("activation", "gelu"),
            "alex": args.alex,
            "arch": "vit",
            "data": "tiny",
            "pooled_only": state.get("pooled_only", True),
        },
        file,
    )
