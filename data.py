"""Images as rows of pixels between 0 and 1: fitting, held-out and test sets. Fitting images fit the block, held-out ones choose or are only reported, test images are only
used for reported numbers. Labels are never used for fitting."""
import os
import pickle

import numpy as np
import torch

HOME = os.path.join(os.path.expanduser(os.getenv("BENDER_DATA", "~/main/data")), "")


def mnist(path=HOME + "MNIST/raw/"):
    """50,000 / 10,000 / 10,000 images of 28 x 28"""
    read = lambda n: np.frombuffer(open(path + n, "rb").read(), np.uint8, offset=16).reshape(-1, 784) / 255.0; tr = read("train-images-idx3-ubyte")[np.random.default_rng(0).permutation(60000)]; return tr[:50000], tr[50000:], read("t10k-images-idx3-ubyte")


def mnist_labels(path=HOME + "MNIST/raw/"):
    read = lambda n: np.frombuffer(open(path + n, "rb").read(), np.uint8, offset=8); tr = read("train-labels-idx1-ubyte")[np.random.default_rng(0).permutation(60000)]; return tr[:50000], tr[50000:], read("t10k-labels-idx1-ubyte")


def cifar100(path=HOME + "cifar-100/cifar-100-python/"):
    """45,000 / 5,000 / 10,000 images of 3 x 32 x 32"""
    read = lambda n: pickle.load(open(path + n, "rb"), encoding="latin1")["data"] / 255.0; tr = read("train")[np.random.default_rng(0).permutation(50000)]; return tr[:45000], tr[45000:], read("test")


SETS = dict(mnist=(mnist, dict(size=28, colours=1)), cifar100=(cifar100, dict(size=32, colours=3)))


def load(name, device="cuda"):
    """the three sets as tensors, and size and colours of the images"""
    read, shape = SETS[name]; return [torch.as_tensor(q, dtype=torch.float32, device=device) for q in read()], shape


def gaussian(sets, seed=0):
    """control: Gaussian points with mean and covariance of the first set. They have no folds; what a block gains here, it gains by winding through the cloud"""
    X = sets[0].double(); m = X.mean(0); C = (X - m).T @ (X - m) / len(X); lam, U = torch.linalg.eigh(C); g = torch.Generator(device=X.device).manual_seed(seed)
    return [(m + torch.randn(len(q), len(m), generator=g, dtype=torch.float64, device=X.device) * lam.clamp(min=0).sqrt() @ U.T).float() for q in sets]
