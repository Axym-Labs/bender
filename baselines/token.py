"""Reference autoencoder for the small patch experiment."""

import torch
from torch import nn

from blocks.patches import patches, pixels


class TransformerAE(nn.Module):
    """Three pre-normalized transformer blocks per side, one code per patch."""

    def __init__(self, size, channels, patch, d, w, activation="relu"):
        super().__init__()
        n = size // patch
        self.shape = (channels, size, patch, n)
        k = channels * patch**2
        self.locate = nn.Parameter(torch.randn(2, n * n, w) * 0.02)
        self.enc = nn.Linear(k, w)
        self.dec = nn.Linear(d, w)

        def body(output):
            return nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        w,
                        4,
                        dim_feedforward=2 * w,
                        dropout=0.0,
                        activation=activation,
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(3)
                ],
                nn.LayerNorm(w),
                nn.Linear(w, output),
            )

        self.to_codes = body(d)
        self.to_values = body(k)

    def encode(self, x):
        c, _, p, n = self.shape
        u = patches(x, n, p, c)
        return self.to_codes(self.enc(u * 4 - 2) + self.locate[0]).flatten(1)

    def decode(self, z):
        c, _s, p, n = self.shape
        u = self.to_values(self.dec(z.view(len(z), n * n, -1)) + self.locate[1])
        return (pixels(u, n, p, c) + 2) / 4

    def forward(self, x, count=None):
        z = self.encode(x)
        return z, self.decode(z[:count])
