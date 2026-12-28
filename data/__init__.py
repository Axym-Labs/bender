"""Images as rows of pixels between 0 and 1: fitting, held-out and test sets. Fitting images fit the block, held-out ones choose or are only reported, test images are only
used for reported numbers. Labels are never used for fitting."""

import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HOME = os.path.join(os.path.expanduser(os.getenv("BENDER_DATA", "~/main/data")), "")


def _splits(train, test, count):
    order = np.random.default_rng(0).permutation(len(train))
    shuffled = train[order]
    return shuffled[:count], shuffled[count:], test


def mnist(path=HOME + "MNIST/raw/"):
    """50,000 / 10,000 / 10,000 images of 28 x 28."""

    def read(split):
        raw = (Path(path) / f"{split}-images-idx3-ubyte").read_bytes()
        return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784) / 255.0

    return _splits(read("train"), read("t10k"), 50000)


def mnist_labels(path=HOME + "MNIST/raw/"):
    def read(split):
        raw = (Path(path) / f"{split}-labels-idx1-ubyte").read_bytes()
        return np.frombuffer(raw, np.uint8, offset=8).copy()

    return _splits(read("train"), read("t10k"), 50000)


def _cifar(path):
    def read(split):
        with (Path(path) / split).open("rb") as f:
            return pickle.load(f, encoding="latin1")

    train, test = read("train"), read("test")
    images = _splits(train["data"] / 255.0, test["data"] / 255.0, 45000)
    labels = _splits(
        np.asarray(train["fine_labels"]), np.asarray(test["fine_labels"]), 45000
    )
    return images, labels


def cifar100(path=HOME + "cifar-100/cifar-100-python/"):
    """45,000 / 5,000 / 10,000 images of 3 x 32 x 32."""
    return _cifar(path)[0]


SETS = {
    "mnist": (mnist, {"size": 28, "colours": 1}),
    "cifar100": (cifar100, {"size": 32, "colours": 3}),
}


def load(name, device="cuda"):
    """the three sets as tensors, and size and colours of the images"""
    read, shape = SETS[name]
    return [
        torch.as_tensor(q, dtype=torch.float32, device=device) for q in read()
    ], shape


def gaussian(sets, seed=0):
    """control: Gaussian points with mean and covariance of the first set. They have no folds; what a block gains here, it gains by winding through the cloud"""
    X = sets[0].double()
    m = X.mean(0)
    C = (X - m).T @ (X - m) / len(X)
    lam, U = torch.linalg.eigh(C)
    g = torch.Generator(device=X.device).manual_seed(seed)
    return [
        (
            m
            + torch.randn(
                len(q), len(m), generator=g, dtype=torch.float64, device=X.device
            )
            * lam.clamp(min=0).sqrt()
            @ U.T
        ).float()
        for q in sets
    ]


def dataset(name, device="cuda"):
    """Labeled splits for evaluation. Pad MNIST for the 32-pixel stack."""
    if name == "mnist":
        sets, shape = load(name, device)
        sets = [F.pad(u.view(-1, 1, 28, 28), (2, 2, 2, 2)).flatten(1) for u in sets]
        labels = mnist_labels()
    elif name == "cifar100":
        _, shape = SETS[name]
        images, labels = _cifar(Path(HOME) / "cifar-100/cifar-100-python")
        sets = [torch.as_tensor(q, dtype=torch.float32, device=device) for q in images]
    else:
        raise ValueError(f"Unknown dataset {name}")
    return (
        sets,
        [torch.as_tensor(y, device=device, dtype=torch.long) for y in labels],
        shape["colours"],
    )
