"""Both image benchmarks compress to the same global and local code."""

import unittest

import torch

from baselines import comparison, vision


class Vision(unittest.TestCase):
    def test_bottleneck(self):
        for arch in [vision, comparison]:
            for size in (32, 64):
                with self.subTest(model=arch.__name__, size=size):
                    enc, dec = arch.Encoder(size).eval(), arch.Decoder(size).eval()
                    x = torch.randn(2, 3, size, size)
                    z, _ = enc(x)
                    self.assertEqual(z.shape, (2, 256))
                    self.assertEqual(enc.global_dim, 224)
                    y = dec(z)
                    self.assertEqual(y.shape, x.shape)
                    (g,) = torch.autograd.grad(y.square().mean(), z)
                    self.assertTrue(torch.isfinite(g).all())
                    for part in (g[:, :224], g[:, 224:]):
                        self.assertGreater(part.norm(), 0)
