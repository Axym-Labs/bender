"""Reproduce the four-block BENDER experiments. Run ./run.sh stack --help."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from bender import BENDER, Config
from blocks import Block, Conv, Dense
from blocks.source import SourceNet
from blocks.stack import construct
from data import dataset
from data.views import flat_views
from experiments.metrics import accuracy, apply, relative_sse
from training.gradient import Learned, train
from training.paired import PairedLoss


def layout(colours, wide=False):
    """Apply the same width caps to both datasets, leaving space for the bend."""
    c = colours
    layers = []
    dims = (
        ((10, 128), (36, 256), (128, 512)) if wide else ((6, 128), (12, 192), (24, 256))
    )
    for size, (limit, k) in zip((32, 16, 8), dims, strict=True):
        m = Conv(size, c, 2)
        c = min(limit, m.patch_dim - 1)
        layers.append((m, c, k))
    return layers + [(Dense(16 * c), 256, 2605 if wide else 512)]


class Objective(PairedLoss):
    def __init__(self, x, weight, l1, bf16=False):
        super().__init__(x, flat_views, weight, whiten=True)
        self.l1 = l1
        self.bf16 = bf16

    def project(self, net, x, n, progress):
        if not self.bf16:
            return super().project(net, x, n, progress)
        # Keep the optional contrastive whitening and all prior statistics in FP32 or above.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, y = super().project(net, x, n, progress)
        return z.float(), y.float()

    def reconstruction(self, a, y, progress):
        if self.l1:
            return self.energy * (4 * (y - a)).abs().mean()
        return super().reconstruction(a, y, progress)


@torch.no_grad()
def initialize(x, layers):
    torch.manual_seed(0)
    blocks = []
    for m, d, k in layers:
        b = Learned(m, d, "project").start(x, k, 0)
        b.w["b"] = m.rows(m.split(x)).mean(0)
        b.sheet()
        blocks.append(b)
        x = apply(lambda y, b=b: b.encode(b.split(y)).flatten(1), x)
    return blocks


def model(c, layers, states):
    if isinstance(states, dict) and "source_blocks" in states:
        return SourceNet.restore(Config(c, 32, latent=256), layers, states)
    blocks = []
    for (m, d, _), w in zip(layers, states, strict=True):
        block = Learned(m, d, "project") if "Q" in w else Block(m, d)
        blocks.append(block.load(w))
    return BENDER.known(Config(c, 32, latent=256), blocks)


@torch.no_grad()
def evaluate(net, x, v, y, t):
    z, q = apply(net.encode, x), apply(net.encode, v)
    r = apply(net.decode, q)
    return {
        "knn": accuracy(z, q, y, t),
        "error": relative_sse(r, v),
    }


def configure(parser):
    parser.add_argument("data", choices=["mnist", "cifar100"])
    parser.add_argument("fit", choices=["forward", "paired", "gradient"])
    parser.add_argument("--out", type=Path, required=True, help="Checkpoint stem")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--l1", action="store_true")
    parser.add_argument("--weight", type=float, default=0.02)
    parser.add_argument(
        "--free",
        action="store_true",
        help="Unconstrained source bends, gradient fit only",
    )
    parser.add_argument(
        "--local-steps",
        type=int,
        choices=[0, 1, 2],
        default=None,
        help="Free model defaults to a learned feedforward read. Use 1 or 2 for the old solver.",
    )
    parser.add_argument("--joint-steps", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="BF16 autocast on the feedforward encoder and decoder",
    )
    parser.add_argument(
        "--tied",
        action="store_true",
        help="Estimate the bend contribution with C = -RV",
    )
    parser.add_argument("--train-seed", type=int, default=123)


def run(args, parser):
    if args.fit != "gradient" and (args.free or args.train_seed != 123):
        parser.error("--free and --train-seed require gradient fitting")
    if not args.free and (args.local_steps is not None or args.joint_steps):
        parser.error("Use --free to change the source bend solver")
    if args.local_steps is None:
        args.local_steps = 0 if args.free else 1
    if args.tied and (not args.free or args.local_steps):
        parser.error("--tied requires a feedforward --free read")
    if args.bf16 and (not args.free or args.local_steps or args.joint_steps):
        parser.error("--bf16 is for the solver-free --free model")
    if args.fit != "gradient" and (args.wide or args.l1 or args.epochs):
        parser.error(
            "Use the compact layout and the local regression loss for construction."
        )
    (x, v, _), (y, t, _), c = dataset(args.data)
    layers = layout(c, args.wide)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    start = time.monotonic()

    def report(epoch):
        if epoch == 1 or epoch == epochs or epoch % 10 == 0:
            s = evaluate(net, x, v, y, t)
            records.append(
                dict(epoch=epoch, sec=round(time.monotonic() - start, 1), **s)
            )
            print(records[-1], flush=True)
            if not np.isfinite(s["error"]):
                raise ValueError("Nonfinite reconstruction error")
            state = net.checkpoint() if args.free else [b.state() for b in net.blocks]
            torch.save(state, args.out.with_suffix(".pt"))
            args.out.with_suffix(".json").write_text(
                json.dumps(
                    {"args": vars(args), "history": records}, default=str, indent=2
                )
                + "\n"
            )

    net = BENDER(Config(c, 32, latent=256))
    if args.fit == "gradient":
        epochs = args.epochs or (100 if args.wide else 60)
        net.blocks = initialize(x, layers)
        if args.free:
            net = SourceNet.from_initial(
                net.config,
                net.blocks,
                args.local_steps,
                args.joint_steps,
                tied=args.tied,
            )
        torch.manual_seed(args.train_seed)
        train(
            net,
            x,
            epochs,
            objective=Objective(x, args.weight, args.l1, args.bf16),
            report=report,
        )
    else:
        epochs = 0
        torch.manual_seed(123)
        pairs = flat_views(x) if args.fit == "paired" else None
        net.blocks = construct(
            x, layers, pairs=pairs, report=lambda i, b: print(i, b.left, flush=True)
        )
        report(0)
