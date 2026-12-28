"""Training-only residual coordinates. The final model has no extra path."""

import torch

from training.paired import PairedLoss


def soft_projection(net, x, count, keep, memory=None, mix=None):
    """Propagate sheet positions and temporarily retain a fraction of each residual.

    The auxiliary coordinates are carried unchanged across the deeper sheets.
    Each inverse uses only its own residual. No residual survives at keep=0.
    """
    if not 0 <= keep <= 1:
        raise ValueError("Invalid residual fraction")
    if keep == 0:
        z = net.encode(x)
        return z, net.decode(z[:count])
    mean = getattr(net, "mean", 0)
    z = x - mean
    extra = []
    for i, b in enumerate(net.blocks):
        a = b.split(z)
        t = b.encode(a)
        # A temporary shear lets deeper sheets see discarded information too.
        coupled = mix is not None and i < len(net.blocks) - 1
        u = t if coupled else t[:count]
        e = a[: len(u)] - b.decode(u)[0]
        r = keep * e if memory is None else memory(b, e, keep)
        extra.append(r[:count])
        z = (t + b.maps.mix(r, mix[i]) if coupled else t).flatten(1)
    y = z[:count]
    for i in reversed(range(len(extra))):
        b, e = net.blocks[i], extra[i]
        if hasattr(b.maps, "G"):
            y = y.reshape(-1, b.M, b.maps.G, b.maps.G)
        if mix is not None and i < len(mix):
            y = y - b.maps.mix(e, mix[i])
        y = b.join(b.decode(y)[0] + e)
    return z, y + mean


class ResidualSchedule(PairedLoss):
    """Retain a decreasing fraction of discarded positions in the training path.

    Supply mix to the optimizer via train(..., extra_parameters=objective.mix).
    The blocks and their saved states contain no temporary coefficients.
    """

    def __init__(
        self,
        net,
        x,
        views,
        strength,
        *,
        whiten=False,
        temp=0.15,
        initial=0.85,
        end=0.75,
    ):
        super().__init__(x, views, strength, temp, whiten=whiten)
        if not (0 <= initial <= 1 and 0 < end <= 1):
            raise ValueError("Check residual retention and end fraction")
        self.initial, self.end = initial, end
        self.mix = [
            torch.nn.Parameter(x.new_zeros(b.maps.patch_dim, b.M))
            for b in net.blocks[:-1]
        ]

    def project(self, net, x, n, progress):
        keep = self.initial * max(0.0, 1 - progress / self.end)
        return soft_projection(net, x, n, keep, mix=self.mix)
