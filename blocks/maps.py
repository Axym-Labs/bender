"""How weights act on images: the only difference between a dense and a convolutional block.

A block sees an image as a map: channels at one place (Dense) or at G x G places (Conv). Weights have the shape (window, in, out): one matrix for every
place of the kernel's window; a dense block has a window of one. Everything a block does is built from the operations below.
"""
import torch
import torch.nn.functional as nn


class Dense:
    """one place, all pixels are its channels; a map is (n, channels)"""
    window = 1
    def __init__(self, pixels):
        self.channels, self.places, self.pixels = pixels, 1, pixels

    def split(self, X):    return X                                                # images as rows of pixels -> maps
    def join(self, x):     return x                                                # and back
    def rows(self, a):     return a                                                # one row per place
    def unrows(self, r):   return r
    def around(self, a):   return a                                                # one row per place: the channels of all places in its window
    def apply(self, a, W): return a @ W[0]                                         # a linear map, the same at every place
    def adjoint(self, r, W): return r @ W[0].T
    def correlate(self, a, r): return (a.T @ r).double()[None]                     # sum over places and images of (what `apply` sees)' r: a set of weights
    def mix(self, a, M):   return a @ M                                            # a matrix on the channels of each place
    def shape(self, v):    return v                                                # a vector of channels, ready to be added to a map


class Conv:
    """places `stride` pixels apart, each with colours x stride^2 channels; a map is (n, channels, G, G); kernels cover `kernel` x `kernel` places,
    places outside the image count as zero"""
    def __init__(self, size=32, colours=3, stride=4, kernel=3):
        self.G, self.p, self.colours, self.size, self.kernel = size // stride, stride, colours, size, kernel
        self.window, self.pad, self.channels, self.places, self.pixels = kernel ** 2, kernel // 2, colours * stride ** 2, self.G ** 2, colours * size ** 2

    def split(self, X):    G, p = self.G, self.p; return X.reshape(-1, self.colours, G, p, G, p).permute(0, 1, 3, 5, 2, 4).reshape(-1, self.channels, G, G)
    def join(self, x):     G, p = self.G, self.p; return x.reshape(-1, self.colours, p, p, G, G).permute(0, 1, 4, 2, 5, 3).reshape(-1, self.pixels)
    def rows(self, a):     return a.permute(0, 2, 3, 1).reshape(-1, a.shape[1])
    def unrows(self, r):   return r.reshape(-1, self.G, self.G, r.shape[1]).permute(0, 3, 1, 2)
    def around(self, a):
        G, k, q = self.G, self.kernel, self.pad; a = nn.pad(a, (q, q, q, q)); return self.rows(torch.cat([a[:, :, i:i + G, j:j + G] for i in range(k) for j in range(k)], 1))
    def weight(self, W):   return W.reshape(self.kernel, self.kernel, *W.shape[1:]).permute(3, 2, 0, 1).contiguous()
    def apply(self, a, W): return nn.conv2d(a, self.weight(W), padding=self.pad) if W.numel() else self.nothing(a, W.shape[2])
    def adjoint(self, r, W): return nn.conv_transpose2d(r, self.weight(W), padding=self.pad) if W.numel() else self.nothing(r, W.shape[1])
    def nothing(self, a, out): return a.new_zeros(len(a), out, self.G, self.G)                      # without folds
    def correlate(self, a, r): return sum((self.around(x).T @ self.rows(y)).double() for x, y in zip(a.split(200), r.split(200))).reshape(self.window, a.shape[1], r.shape[1])
    def mix(self, a, M):   return torch.einsum("nqab,qr->nrab", a, M)
    def shape(self, v):    return v[:, None, None]
