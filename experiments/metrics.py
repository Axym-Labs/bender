"""Shared evaluation primitives. The fitting bank sets the whitening transform."""

import torch
from torch import nn
from torch.nn import functional as F

from densities.flow import draw, learn


def apply(f, x, *aligned):
    """Apply a function in batches to one or more aligned tensors."""
    if any(len(v) != len(x) for v in aligned):
        raise ValueError("Batch inputs must have equal lengths")
    batches = (v.split(256) for v in (x, *aligned))
    return torch.cat([f(*batch) for batch in zip(*batches, strict=True)])


@torch.no_grad()
def accuracy(z, q, y, t):
    """Whiten from the bank only. Cosine 8-NN, closest tied class wins."""
    mu = z.mean(0)
    bank = z - mu
    eig, U = torch.linalg.eigh((bank.double().T @ bank.double()) / len(bank))
    keep = eig > eig.max() * 1e-10
    W = (U[:, keep] / eig[keep].sqrt()).float()
    a, b = bank @ W, (q - mu) @ W
    centre = a.mean(0)
    a, b = F.normalize(a - centre), F.normalize(b - centre)
    pred = []
    for v in b.split(512):
        sim = v @ a.T
        s, ix = sim.topk(9)
        ties = (s[:, 1:] == s[:, :-1]).any(1)
        if ties.any():
            ix[ties] = sim[ties].argsort(dim=1, descending=True, stable=True)[:, :9]
        labels = y[ix[:, :8]]
        votes = (labels[:, :, None] == labels[:, None, :]).sum(2)
        pred.append(labels.gather(1, votes.argmax(1, keepdim=True))[:, 0])
    return float((torch.cat(pred) == t).float().mean()) * 100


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


def inception_features():
    """Initialize the optional FID network only for image evaluation."""
    from pytorch_fid.inception import InceptionV3

    inc = InceptionV3([3]).eval().to("cuda", memory_format=torch.channels_last)

    def features(images):
        return torch.cat(
            [
                inc(b.contiguous(memory_format=torch.channels_last))[0].flatten(1)
                for b in images.split(128)
            ]
        )

    return features


def sample_codes(codes, updates, count):
    with torch.enable_grad():
        flow = learn(codes, updates)
    return draw(*flow, count, 416)


def relative_sse(r, v):
    return float((r - v).square().sum() / (v - v.mean(0)).square().sum())
