"""Tests for training-only residuals and forward-fitted straight positions."""

import unittest

import torch

from baselines.gradient import Learned, network, train
from baselines.residual import ResidualSchedule, soft_projection
from blocks import Conv, Dense, dev
from blocks.residual_rank import OnlineMoments, residual_rank


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        self.x = torch.randn(256, 16, device=dev)

    def test_schedule(self):
        x = self.x
        net = network(x, {"size": 4, "colours": 1}, "dense", [8, 4], [12, 7])
        obj = ResidualSchedule(
            net, x, lambda a: (a, a.roll(1, 1)), 0.02, whiten=True, end=0.25
        )
        before = [list(b.state()) for b in net.blocks]
        train(net, x, 2, batch=32, objective=obj, extra_parameters=obj.mix)
        self.assertGreater(float(obj.mix[0].norm()), 0)
        self.assertEqual(before, [list(b.state()) for b in net.blocks])
        z, y = obj.project(net, x, 64, 0.25)
        torch.testing.assert_close(z, net.encode(x))
        torch.testing.assert_close(y, net.decode(z[:64]))
        _, identity = soft_projection(net, x, 64, 1, mix=obj.mix)
        torch.testing.assert_close(identity, x[:64], atol=1e-5, rtol=1e-5)

    def test_centered_spectrum(self):
        x = self.x
        q = torch.eye(16, 3, device=dev)
        for decay in [1, 0.8]:
            s = OnlineMoments(decay)
            batches = x.split(37)
            for batch in batches:
                s.add(batch)
            vals, basis, bias = s.spectrum(q)
            weights = torch.cat(
                [
                    x.new_full((len(a),), decay**i, dtype=torch.double)
                    for i, a in enumerate(reversed(batches))
                ][::-1]
            )
            weights = weights / weights.sum()
            z = x[:, 3:].double()
            mu = weights @ z
            cov = (z - mu).T @ (weights[:, None] * (z - mu))
            torch.testing.assert_close(bias[3:], mu.float())
            torch.testing.assert_close(
                (basis[3:] * vals.float()) @ basis[3:].T, cov.float()
            )

    def test_extra_coordinates(self):
        for m in [Dense(16), Conv(4, 1, 2), Conv(4, 1, 4)]:
            x = self.x
            b = Learned(m, 2, "project").start(x, 6, 0)
            b.w["V"].normal_(std=0.1)
            b.sheet()
            a = b.split(x)
            h, s = residual_rank(b, x, extra=1, batch=31)
            k, _ = residual_rank(b, x, price=float(s[:2].mean()))
            self.assertEqual(k.M, 3)
            torch.testing.assert_close(
                h.u.T @ b.normal, x.new_zeros(1, 2), atol=1e-6, rtol=0.0
            )
            z = h.encode(a)
            torch.testing.assert_close(h.encode(h.decode(z)), z, atol=2e-5, rtol=1e-5)
            t = residual_rank(b, x, extra=0)[0]
            torch.testing.assert_close(t.encode(a), b.encode(a))
            with self.assertRaises(ValueError):
                residual_rank(b, x, extra=m.patch_dim)
            with self.assertRaises(ValueError):
                residual_rank(b, x, extra=1, price=0.1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
