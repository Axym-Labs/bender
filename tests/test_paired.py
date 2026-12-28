"""Tests for paired fitting. Run with ./run.sh -m unittest tests.test_paired."""

import unittest

import torch

from bender import BENDER, Config
from blocks import dev
from training.gradient import network, train
from training.paired import PairedLoss, contrast, paired_axes


class Paired(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.x = torch.randn(256, 16, device=dev)

    def test_nuisance(self):
        # A low-energy shared coordinate and a high-energy nuisance with reversed sign.
        x = torch.tensor(
            [[1.0, 2.0], [1.0, -2.0], [-1.0, 2.0], [-1.0, -2.0]], device=dev
        )
        y = x.clone()
        y[:, 1] *= -1
        p, c, k = paired_axes(x, y, 1, 0)
        self.assertAlmostEqual(float(p[1].abs()), 1)
        self.assertAlmostEqual(float(c), 0.8)
        self.assertAlmostEqual(float(k), -1)
        q, c, k = paired_axes(x, y, 1, 1)
        self.assertAlmostEqual(float(q[0].abs()), 1)
        self.assertAlmostEqual(float(c), 0.2)
        self.assertAlmostEqual(float(k), 1)

    def test_generalized_objective(self):
        x, y = self.x.double().chunk(2)
        q, rec, agree = paired_axes(x, y, 4, 0.5)
        x = x - x.mean(0)
        y = y - y.mean(0)
        c = (x.T @ x + y.T @ y) / (2 * len(x))
        k = (x.T @ y + y.T @ x) / (2 * len(x))
        ident = torch.eye(4, dtype=q.dtype, device=dev)
        torch.testing.assert_close(q.T @ q, ident)
        w = q @ torch.linalg.inv(torch.linalg.cholesky(q.T @ c @ q).T)
        torch.testing.assert_close(w.T @ c @ w, ident)
        torch.testing.assert_close(rec, (c @ w).square().sum() / c.trace())
        torch.testing.assert_close(agree, 1 - ((x - y) @ w).square().mean() / 2)
        # Within the chosen subspace every constrained first variation vanishes.
        h = c @ c / c.trace() + 0.5 * k / 4
        torch.testing.assert_close(h @ w, c @ w @ (w.T @ h @ w))

    def test_location_permutations(self):
        x, y = self.x.reshape(256, 4, 2, 2).chunk(2)
        q, *_ = paired_axes(x, y, 2, 1)
        p, *_ = paired_axes(x.flip(2), y.flip(3), 2, 1)
        torch.testing.assert_close(q @ q.T, p @ p.T, atol=2e-6, rtol=2e-6)
        with self.assertRaises(ValueError):
            paired_axes(x * 0, y * 0, 2, 1)

    def test_forward_and_gradient(self):
        x = self.x
        y = x + 0.5 * torch.randn_like(x)
        for block in ("dense", "conv"):
            cfg = Config(
                size=4, colours=1, block=block, latent=2, patch=2, folds=3, rounds=2
            )
            net = BENDER(cfg).fit_block(x, pairs=(x, y))
            b = net.block
            torch.testing.assert_close(b.normal, b.paired_normal)
            torch.testing.assert_close(
                b.V @ b.normal, torch.zeros_like(b.V @ b.normal), atol=1e-5, rtol=0.0
            )
            t = net.encode(x)
            torch.testing.assert_close(
                net.encode(net.decode(t)), t, rtol=1e-4, atol=1e-4
            )
            g = network(x, {"size": 4, "colours": 1}, block, [2], [3], patch=2)
            objective = PairedLoss(x, lambda a: (a, a.roll(1, 1)), 0.04)
            train(g, x, 2, batch=32, objective=objective)
            self.assertTrue(torch.isfinite(g.encode(x)).all())

    def test_whitening(self):
        x = self.x.double().requires_grad_()
        rotation = torch.linalg.qr(torch.randn(16, 16, device=dev, dtype=x.dtype)).Q
        loss = contrast(x, whiten=True)
        other = contrast(x @ rotation, whiten=True)
        torch.testing.assert_close(loss, other, rtol=1e-5, atol=1e-6)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            contrast(x[:16], whiten=True)

    def test_pairing_and_scale(self):
        x = self.x[:32].requires_grad_()
        loss = contrast(torch.cat([x, x]))
        self.assertLess(
            float(loss.detach()), float(contrast(torch.cat([x, x.roll(1, 0)])).detach())
        )
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.norm()), 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
