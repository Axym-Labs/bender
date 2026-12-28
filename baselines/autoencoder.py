"""An ordinary convolutional autoencoder trained with Adam: what a code of this size allows, without folds, sheets or shared weights between encoder and decoder.

    ./run.sh baseline plain --depth 3 --latent 4 --grid 8        # code: 4 channels at 8 x 8 locations, 256 numbers

depth: layers in the encoder and in the decoder. The first ones halve the resolution until the grid is reached, the others keep it.
"""

import time

import torch
from torch import nn

import data


def network(colours, size, grid, latent, depth, width):
    halvings = (size // grid).bit_length() - 1
    assert depth >= halvings
    half = [i < halvings for i in range(depth)]
    w = [width * 2 ** min(i, 2) for i in range(depth)]
    enc, dec = [], []
    for i in range(depth):
        a, b = colours if i == 0 else w[i - 1], latent if i == depth - 1 else w[i]
        enc += [
            nn.Conv2d(a, b, 4, 2, 1) if half[i] else nn.Conv2d(a, b, 3, padding=1),
            nn.ReLU(),
        ]
        c = latent if i == depth - 1 else w[i]
        dec = [
            nn.ConvTranspose2d(c, a, 4, 2, 1)
            if half[i]
            else nn.Conv2d(c, a, 3, padding=1),
            nn.ReLU(),
        ] + dec
    return nn.Sequential(*enc[:-1], *dec[:-1])


def configure(ap):
    ap.add_argument("data", nargs="?", choices=data.SETS, default="cifar100")
    ap.add_argument("--lr", type=float, default=1e-3)
    for n, v in (
        ("depth", 3),
        ("latent", 4),
        ("grid", 8),
        ("width", 128),
        ("epochs", 60),
        ("batch", 128),
        ("seed", 0),
    ):
        ap.add_argument("--" + n, type=int, default=v)


def run(a, ap):
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    (Xf, Xv, Xt), s = data.load(a.data)
    mu = Xf.mean(0)
    im = lambda X: (
        ((X - mu) / 0.25)
        .reshape(-1, s["colours"], s["size"], s["size"])
        .to(memory_format=torch.channels_last)
    )
    net = (
        network(s["colours"], s["size"], a.grid, a.latent, a.depth, a.width)
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    x = im(Xf)
    each = len(x) // a.batch
    opt = torch.optim.Adam(net.parameters(), a.lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * each, pct_start=0.1
    )
    t0 = time.time()

    def error(X):
        with torch.no_grad():
            z = im(X)
            return float(
                sum((net(q) - q).square().double().sum() for q in z.split(1000))
                / (z - z.mean(0)).square().double().sum()
            )

    for ep in range(1, a.epochs + 1):
        for i in torch.randperm(len(x), device="cuda")[: each * a.batch].split(a.batch):
            q = x[i]
            loss = (net(q) - q).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
        if ep % max(1, a.epochs // 4) == 0:
            print(
                f"{a.data}, depth {a.depth}, code {a.latent} x {a.grid} x {a.grid}, width {a.width}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, epoch {ep} of {a.epochs}: fitting {error(Xf[:10000]):.4f}, held out {error(Xv):.4f}, test {error(Xt):.4f} [{time.time() - t0:.0f} s]",
                flush=True,
            )
