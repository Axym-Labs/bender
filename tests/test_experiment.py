"""Small CPU-compatible integration tests for the released mixed stack."""

import unittest

import torch

from bender import BENDER, Config
from blocks import Conv, Dense, dev
from blocks.stack import construct
from densities import Mixture
from experiments.metrics import accuracy, apply
from experiments.stack import initialize, layout, model
from training.gradient import train


class Pipeline(unittest.TestCase):
    def test_batch_alignment(self):
        x = torch.arange(513)
        y = x.flip(0)
        torch.testing.assert_close(apply(torch.sub, x, y), x - y)
        with self.assertRaises(ValueError):
            apply(torch.sub, x, y[:-1])

    def setUp(self):
        # Inverse identities use full float32 convolution precision.
        self.addCleanup(
            setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32
        )
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(3)
        self.x = torch.randn(256, 64, device=dev)
        self.layout = [(Conv(8, 1, 2), 3, 5), (Conv(4, 3, 2), 4, 7), (Dense(16), 6, 9)]

    def test_stack(self):
        for kind in ("forward", "paired", "gradient"):
            net = BENDER(Config(1, 8, latent=6))
            if kind == "gradient":
                net.blocks = initialize(self.x, self.layout)
                train(net, self.x, 2, batch=32)
            else:
                pairs = (
                    (self.x, self.x + 0.1 * torch.randn_like(self.x))
                    if kind == "paired"
                    else None
                )
                net.blocks = construct(
                    self.x, self.layout, pairs=pairs, spatial_rounds=2, dense_rounds=3
                )
            z = net.encode(self.x)
            self.assertEqual(z.shape, (256, 6))
            torch.testing.assert_close(
                net.encode(net.decode(z)), z, atol=2e-5, rtol=2e-5
            )
            clone = model(1, self.layout, [b.state() for b in net.blocks])
            torch.testing.assert_close(clone.encode(self.x), z)
            net.density = Mixture(z, 4, steps=2)
            a = self.x[:10]
            known = torch.rand_like(a) > 0.5
            out = net.fill_in(a, known, variance=0.1, steps=3)
            perturbed = net.fill_in(a + 10 * (~known), known, variance=0.1, steps=3)
            torch.testing.assert_close(out, perturbed)
            torch.testing.assert_close(out[known], a[known])
            self.assertTrue(torch.isfinite(net.denoise(a, 0.1, steps=3)).all())

    def test_width(self):
        for c in (1, 3):
            for wide in (False, True):
                layers = layout(c, wide)
                for m, d, _ in layers:
                    self.assertLess(d, m.patch_dim)
                self.assertEqual(layers[-1][1], 256)

    def test_readout(self):
        # Equal examples and equal votes resolve to the first bank label.
        labels = torch.tensor([1, 0] * 8, device=dev)
        bank = torch.ones(16, 3, device=dev)
        self.assertEqual(accuracy(bank, bank[:1], labels, labels[:1]), 100)


if __name__ == "__main__":
    unittest.main()
