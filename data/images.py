"""Image tensors for the token and vision experiments."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from data import HOME, dataset


def tiny_split(root):
    """Shuffle 100k train images, reserve 10k, keep last copy of any duplicate.

    Include the official validation set in duplicate detection. Leave it out
    of the two splits used by this pilot.
    """
    from PIL import Image

    ids = {w: i for i, w in enumerate(sorted((root / "wnids.txt").read_text().split()))}
    train = sorted((root / "train").glob("*/images/*.JPEG"))
    held = sorted((root / "val/images").glob("*.JPEG"))
    if len(train) != 100000 or len(held) != 10000:
        raise ValueError(f"Expected the complete Tiny ImageNet release in {root}")
    train = [train[i] for i in np.random.default_rng(0).permutation(len(train))]
    labels = np.array([ids[p.parent.parent.name] for p in train])
    rgb = np.empty((len(train), 64, 64, 3), dtype=np.uint8)
    last = {}
    for i, path in enumerate(train + held):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        last[hashlib.sha256(pixels).digest()] = i
        if i < len(train):
            rgb[i] = pixels
    indices = np.array(sorted(i for i in last.values() if i < len(train)))
    return rgb, labels, indices


def datasets(name, test=False):
    """Image batches and labels. Keep native resolution for these models."""
    if name != "tiny":
        (x, v, held), (y, t, held_labels), c = dataset(name)
        if test:
            v, t = held, held_labels
        x, v = (a.view(-1, c, 32, 32) for a in (x, v))
        if name == "mnist":
            x, v = (a[:, :, 2:-2, 2:-2].contiguous() for a in (x, v))
        return x, v, y, t
    root = Path(HOME) / "tiny-imagenet-200"
    rgb, labels, ids = tiny_split(root)
    count = int((ids < 90000).sum())
    if test:
        ids = ids[:count]
    x = torch.from_numpy(rgb[ids]).permute(0, 3, 1, 2).contiguous().cuda().float() / 255
    y = torch.from_numpy(labels[ids]).cuda()
    if not test:
        return x[:count], x[count:], y[:count], y[count:]
    # The official Tiny validation set is held out until final evaluation.
    from PIL import Image

    classes = {
        w: i for i, w in enumerate(sorted((root / "wnids.txt").read_text().split()))
    }
    ann = {
        a: classes[b]
        for a, b, *_ in (
            r.split()
            for r in (root / "val/val_annotations.txt").read_text().splitlines()
        )
    }
    paths = sorted((root / "val/images").glob("*.JPEG"))

    def read(path):
        with Image.open(path) as im:
            return np.array(im.convert("RGB"))

    v = (
        torch.as_tensor(np.stack([read(p) for p in paths]), device="cuda")
        .permute(0, 3, 1, 2)
        .float()
        / 255.0
    )
    t = torch.tensor([ann[p.name] for p in paths], device="cuda")
    return x, v, y, t
