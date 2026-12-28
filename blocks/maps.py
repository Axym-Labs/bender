"""How weights act on images: the only difference between a dense and a convolutional block.

A block sees an image as a feature map: all pixels at one location (Dense), or patches of pixels at G x G spatial locations (Conv). Weights have the shape (window, in, out): one matrix for every
location of the kernel's window; a dense block has a window of one. Everything a block does is built from the operations below.
"""

import torch
import torch.nn.functional as nn


class Dense:
    """one location, its patch is the whole image; a map is (n, pixels)"""

    window = 1

    def __init__(self, pixels):
        self.patch_dim, self.locations, self.pixels = pixels, 1, pixels

    def split(self, X):
        return X  # images as rows of pixels -> maps

    def join(self, x):
        return x  # and back

    def rows(self, a):
        return a  # one row per location

    def unrows(self, r):
        return r

    def around(self, a):
        return a  # one row per location: the values at all locations in its window

    def apply(self, a, W):
        return a @ W[0]  # a linear map, the same at every location

    def adjoint(self, r, W):
        return r @ W[0].T

    def correlate(self, a, r):
        return (a.T @ r).double()[
            None
        ]  # sum over locations and images of (what `apply` sees)' r: a set of weights

    def mix(self, a, M):
        return a @ M  # a matrix on the values of each location

    def shape(self, v):
        return v  # one vector for all locations, ready to be added to a map


class Conv:
    """one location per `patch` x `patch` pixels (the patches do not overlap); the image is a map (n, patch_dim, G, G) with patch_dim = colours x patch^2; kernels cover `kernel` x `kernel` locations,
    locations outside the image count as zero"""

    def __init__(self, size=32, colours=3, patch=4, kernel=3):
        self.G, self.p, self.colours, self.size, self.kernel = (
            size // patch,
            patch,
            colours,
            size,
            kernel,
        )
        self.window, self.pad, self.patch_dim, self.locations, self.pixels = (
            kernel**2,
            kernel // 2,
            colours * patch**2,
            self.G**2,
            colours * size**2,
        )

    def split(self, X):
        G, p = self.G, self.p
        return (
            X.reshape(-1, self.colours, G, p, G, p)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(-1, self.patch_dim, G, G)
        )

    def join(self, x):
        G, p = self.G, self.p
        return (
            x.reshape(-1, self.colours, p, p, G, G)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(-1, self.pixels)
        )

    def rows(self, a):
        return a.permute(0, 2, 3, 1).reshape(-1, a.shape[1])

    def unrows(self, r):
        return r.reshape(-1, self.G, self.G, r.shape[1]).permute(0, 3, 1, 2)

    def around(self, a):
        G, k, q = self.G, self.kernel, self.pad
        a = nn.pad(a, (q, q, q, q))
        return self.rows(
            torch.cat(
                [a[:, :, i : i + G, j : j + G] for i in range(k) for j in range(k)], 1
            )
        )

    def weight(self, W):
        return (
            W.reshape(self.kernel, self.kernel, *W.shape[1:])
            .permute(3, 2, 0, 1)
            .contiguous()
        )

    def apply(self, a, W):
        return (
            nn.conv2d(a, self.weight(W), padding=self.pad)
            if W.numel()
            else self.nothing(a, W.shape[2])
        )

    def adjoint(self, r, W):
        return (
            nn.conv_transpose2d(r, self.weight(W), padding=self.pad)
            if W.numel()
            else self.nothing(r, W.shape[1])
        )

    def nothing(self, a, out):
        return a.new_zeros(len(a), out, self.G, self.G)  # without folds

    def correlate(self, a, r):
        return sum(
            (self.around(x).T @ self.rows(y)).double()
            for x, y in zip(a.split(200), r.split(200))
        ).reshape(self.window, a.shape[1], r.shape[1])

    def mix(self, a, M):
        return torch.einsum("nqab,qr->nrab", a, M)

    def shape(self, v):
        return v[:, None, None]
