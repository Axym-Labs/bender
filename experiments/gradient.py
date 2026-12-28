"""The network trained end to end with Adam: the reference for the fit by regressions.

    ./run.sh gradient --data mnist --block dense --latent 50 --folds 2000 --epochs 360
    ./run.sh gradient --data cifar100 --block conv --latent 4 --folds 500 --passes 4 --epochs 90
    ./run.sh gradient --latent 96,32 --folds 1500 --epochs 360       # two dense blocks: the sheet coordinates of the first are the input of the second

The image reconstruction loss is backpropagated through the same sheets in both directions.
By default the sheet priors center the creases and regularize bend sensitivity outside
the innermost block. Use --priors none to reproduce the old reconstruction objective.
The encoder options are
  project (default) read normal coordinates and correct by Block.encode, as in forward fitting
  back    t is read off by a free matrix, then `passes` times what is left goes back through the folds; a pass ends with fitted M x M matrices instead of a solved system
  stack   control without the way back: the block itself, stacked `passes` times, z <- z + relu(t N - c) V, with its own reading of t in every layer
For back and stack, passes = 0 reads t only. A pass there and back costs two passes through the block, a stacked block one. The images are centred by their mean image before the network.
"""

import time

import torch

import data
from blocks import DEFAULT_CG_STEPS
from training.gradient import network, train
from training.priors import MODES


def configure(ap):
    ap.add_argument("--data", choices=data.SETS, default="mnist")
    ap.add_argument("--block", choices=["dense", "conv"], default="dense")
    ap.add_argument(
        "--encoder", choices=["project", "back", "stack"], default="project"
    )
    ap.add_argument("--priors", choices=MODES, default="both")
    ap.add_argument("--phi", choices=["relu", "tanh", "softplus"], default="relu")
    ap.add_argument("--latent", default="50")
    ap.add_argument("--folds", default="2000")
    ap.add_argument(
        "--passes",
        type=int,
        help="Directional passes for project (default one correction), learned updates otherwise (default 3)",
    )
    ap.add_argument("--cg_steps", type=int, default=DEFAULT_CG_STEPS)
    for n, v in (
        ("patch", 4),
        ("kernel", 3),
        ("epochs", 120),
        ("batch", 256),
        ("seed", 0),
    ):
        ap.add_argument("--" + n, type=int, default=v)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save")


def run(a, ap):
    torch.manual_seed(a.seed)
    (Xf, Xv, Xt), shape = data.load(a.data)
    mean = Xf.mean(0)
    W = [int(v) for v in a.latent.split(",")]
    K = [int(v) for v in a.folds.split(",")]
    K = K * len(W) if len(K) == 1 else K
    net = network(
        Xf - mean,
        shape,
        a.block,
        W,
        K,
        a.passes,
        a.encoder,
        a.patch,
        a.kernel,
        cg_steps=a.cg_steps,
        phi=a.phi,
    )
    passes = (
        net.blocks[0].passes if a.encoder == "project" else len(net.blocks[0].steps)
    )
    t0 = time.time()

    print(f"encoder={a.encoder}, priors={a.priors}")

    def report(ep):
        if ep % max(1, a.epochs // 3) == 0:
            print(
                f"{a.data}, {a.block}, {a.latent} latent, {a.folds} folds, {passes} passes ({a.encoder}), epoch {ep} of {a.epochs}: fitting {net.error(Xf[:10000] - mean):.4f}, held out {net.error(Xv - mean):.4f}, test {net.error(Xt - mean):.4f} [{time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB]",
                flush=True,
            )

    train(net, Xf - mean, a.epochs, a.batch, a.lr, report, priors=a.priors)
    if a.save:
        torch.save(
            {
                "mean": mean,
                "encoder": a.encoder,
                "priors": a.priors,
                "passes": passes,
                "cg_steps": a.cg_steps,
                "blocks": [B.state() for B in net.blocks],
            },
            a.save,
        )
