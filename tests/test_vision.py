"""Both image benchmarks compress to the same global and local code."""

import unittest

import torch

from baselines import cnn, vit


class Vision(unittest.TestCase):
    def test_bottleneck(self):
        for arch in [vit, cnn]:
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

    def test_load_pair(self):
        from experiments.vision import load_pair, networks

        for conditioned in (True, False):
            with self.subTest(conditioned=conditioned), torch.no_grad():
                pair = networks("vit", conditioned, legacy_gelu=not conditioned)
                enc, dec = (m.eval() for m in pair)
                state = {
                    "arch": "vit",
                    "enc": enc.state_dict(),
                    "dec": dec.state_dict(),
                }
                if conditioned:
                    state.update(condition_only=True, activation="relu")
                x = torch.randn(2, 3, 32, 32)
                e, d = (m.eval() for m in load_pair(state, "vit", conditioned))
                torch.testing.assert_close(d(e(x)[0]), dec(enc(x)[0]))
                with self.assertRaises(ValueError):
                    load_pair(state, "vit", not conditioned)
                with self.assertRaises(ValueError):
                    load_pair(state, "vit", conditioned, solver=True)
