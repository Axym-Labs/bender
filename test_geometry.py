"""Numerical checks of the general bend, projection and mixed stack."""

import unittest
from tempfile import TemporaryDirectory

import torch

from baselines.gradient import network, train
from bender import BENDER, Config
from blocks import Shear, dev


class Geometry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.x = torch.randn(256, 16, device=dev)

    def test_shear(self):
        n = torch.eye(4, dtype=torch.double)[:, :2]
        v = torch.eye(4, dtype=torch.double)[2:]
        x = torch.randn(4, dtype=torch.double)
        for f in (torch.sin, torch.sign, torch.square, lambda a: a.flip(0).softmax(0)):
            bend = Shear(n, torch.zeros(2), v, f)
            torch.testing.assert_close(bend.inverse(bend(x)), x)
            torch.testing.assert_close(bend(bend.inverse(x)), x)
            torch.testing.assert_close(bend(x) @ n, x @ n)
            self.assertAlmostEqual(
                torch.autograd.functional.jacobian(bend, x).det().item(), 1
            )
        with self.assertRaises(ValueError):
            Shear(n, torch.zeros(2), v.flip(1))

    def test_sheet(self):
        for kind in ("dense", "conv"):
            for phi in ("relu", "softplus", "tanh"):
                cfg = Config(
                    1, 4, block=kind, patch=2, latent=2, folds=6, rounds=2, phi=phi
                )
                net = BENDER(cfg).fit_block(self.x)
                b = net.block
                x = b.split(self.x)
                t = net.encode(self.x)
                dx, dt = torch.randn_like(x), torch.randn_like(t)
                y, slopes = b.decode(t)
                torch.testing.assert_close(b.coordinates(y), t, atol=5e-5, rtol=1e-5)
                # A smooth profile can give large, mutually cancelling shifts in fp32.
                y1 = b.fold(x)
                torch.testing.assert_close(
                    b.unfold(y1), x, atol=5e-6 * float(y1.abs().max()), rtol=1e-5
                )
                _, jvp = torch.autograd.functional.jvp(
                    lambda u, b=b: b.decode(u)[0], t, dt
                )
                torch.testing.assert_close(b.slope(dt, slopes), jvp)
                torch.testing.assert_close(
                    (b.back(dx, slopes) * dt).sum(),
                    (dx * jvp).sum(),
                    atol=1e-4,
                    rtol=1e-4,
                )
                with TemporaryDirectory() as d:
                    net.save(d + "/net.pt")
                    torch.testing.assert_close(
                        BENDER.load(d + "/net.pt").encode(self.x), t
                    )
                g = network(
                    self.x, {"size": 4, "colours": 1}, kind, [2], [6], patch=2, phi=phi
                )
                train(g, self.x, 2, batch=32)
                self.assertTrue(torch.isfinite(g.encode(self.x)).all())

    def test_mixed(self):
        g = network(self.x, {"size": 4, "colours": 1}, "conv", [2], [6], patch=2)
        h = network(
            g.encode(self.x).flatten(1), {"size": 2, "colours": 2}, "dense", [3], [6]
        )
        g.blocks.extend(h.blocks)
        train(g, self.x, 2, batch=32)
        z = g.encode(self.x)
        self.assertEqual(g.sheet_coordinates, 3)
        torch.testing.assert_close(g.encode(g.decode(z)), z, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
