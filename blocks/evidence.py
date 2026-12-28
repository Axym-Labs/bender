"""Inward likelihood update for a generator with no required inverse.

The proposal supplies the expansion point, not the final code. For residual
r=x-G(z), a local Gaussian pixel likelihood contributes information J'J and
score J'r. One CG step from zero gives the least-squares update along J'r.
Here the noise is at the pixels, and all intervening maps are deterministic.
"""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class ConditionalBN(nn.BatchNorm2d):
    """Hold the normalization frame fixed while linearizing individual images."""

    linearizing = False

    def forward(self, x):
        if not (self.training and self.linearizing):
            return super().forward(x)
        var, mean = torch.var_mean(x.detach().float(), (0, 2, 3), correction=0)
        return F.batch_norm(x, mean, var, self.weight, self.bias, False, 0.0, self.eps)


def prepare_decoder(module):
    """Use one ordinary running-statistics update per batch, on the corrected codes."""
    for name, m in module.named_children():
        if isinstance(m, nn.BatchNorm2d):
            n = ConditionalBN(
                m.num_features,
                m.eps,
                m.momentum,
                m.affine,
                m.track_running_stats,
                device=m.weight.device,
                dtype=m.weight.dtype,
            )
            n.load_state_dict(m.state_dict())
            setattr(module, name, n.train(m.training))
        else:
            prepare_decoder(m)
    return module


@contextmanager
def local_frame(decoder):
    layers = [m for m in decoder.modules() if isinstance(m, ConditionalBN)]
    try:
        for m in layers:
            m.linearizing = True
        # The fused attention kernel lacks the double backward used for Jd.
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        for m in layers:
            m.linearizing = False


def correct(decoder, z, x):
    """Optimize all coordinates jointly. No Jacobian is formed explicitly."""
    training = torch.is_grad_enabled()
    with torch.enable_grad(), local_frame(decoder):
        if not training or not z.requires_grad:
            z = z.detach().requires_grad_()
        predicted = decoder(z)
        r = x - predicted
        (g,) = torch.autograd.grad(predicted, z, r, create_graph=True)
        (jg,) = torch.autograd.grad(g, r, g, create_graph=training)
        scale = g.square().sum(1, keepdim=True) / jg.flatten(1).square().sum(
            1, keepdim=True
        ).clamp_min(1.0e-20)
        result = z + scale * g
    return result if training else result.detach()
