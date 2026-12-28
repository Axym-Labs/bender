"""Reference checks for gradient sheet priors. Run with ./run.sh baselines/test_priors.py."""

import unittest

import torch

from baselines.gradient import Learned, network, train
from baselines.priors import sheet_priors
from blocks import Block, Conv, Dense, dev


class Priors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.rng = torch.Generator(device=dev).manual_seed(7)
        self.x = torch.randn(256, 16, device=dev)
        self.net = network(self.x, {"size": 4, "colours": 1}, "dense", [6, 3], [7, 4])
        for b in self.net.blocks:
            b.w["V"].normal_(std=0.2)
            b.sheet()

    def test_projection_is_propagated(self):
        x = self.x
        for b in self.net.blocks:
            x = Block.encode(b, x)
            torch.testing.assert_close(
                b.encode(b.decode(x)[0]), x, rtol=1e-4, atol=2e-5
            )
        torch.testing.assert_close(x, self.net.encode(self.x))
        for mode in ("none", "offset", "bend", "both"):
            stats = sheet_priors(self.net, self.x, mode, self.rng)
            self.assertEqual(
                sum(p.inverse_metric is not None for p in stats),
                2 if mode in ("offset", "both") else 0,
            )
            self.assertEqual(
                sum(p.line is not None for p in stats),
                1 if mode in ("bend", "both") else 0,
            )

    def test_offset(self):
        p = sheet_priors(self.net, self.x, "both", self.rng)[0]
        repeat = sheet_priors(self.net, self.x.repeat(2, 1), "offset", self.rng)[0]
        torch.testing.assert_close(repeat.offset_weight * 2, p.offset_weight)
        b = p.block
        b.c = (p.mean @ b.N).sum(0)
        self.assertEqual(float(p.offset()), 0)
        b.c = (b.c + 1).requires_grad_()
        loss = p.offset()
        self.assertTrue((torch.autograd.grad(loss, b.c)[0] > 0).all())
        b.c = b.c * 5
        b.N = b.N * 5
        torch.testing.assert_close(loss, p.offset(), atol=1e-10, rtol=1e-5)

    def test_dense_and_conv_directional_penalty(self):
        for m in (Dense(16), Conv(4, 1, 2)):
            b = Learned(m, 2, "project").start(self.x, 5, 0)
            b.w["V"].normal_(std=0.1)
            b.sheet()
            self.net.blocks[0] = b
            p = sheet_priors(self.net, self.x, "bend", self.rng)[0]
            t = p.positions
            d = t.roll(1, 0) - t.mean(0)
            self.assertGreater(float(p.bend(t, d)), 0.0)
            # Compare to differentiation of the actual decoder, including conv boundaries.
            tangent = torch.autograd.functional.jvp(
                lambda u, b=b: b.decode(u)[0], t, d
            )[1]
            target = (
                p.bend_weight * (tangent - m.mix(d, p.line)).square().sum() / len(t)
            )
            torch.testing.assert_close(p.bend(t, d), target)
            b.L.zero_()
            b.L[m.window // 2] = p.line
            b.V.zero_()
            self.assertLess(float(p.bend(t, d)), 1e-10)

    def test_bend_matches_exact_dense_covariance(self):
        p = sheet_priors(self.net, self.x, "bend", self.rng)[0]
        b, t = p.block, p.positions
        _, on = b.activations(t)
        slopes = b.L[0] + (b.N[0][None] * on[:, None, :]) @ b.V[0]
        shift = t - t.mean(0)
        cov = shift.T @ shift / len(t)
        bend = slopes - p.line
        expected = p.bend_weight * (bend * (cov @ bend)).sum() / len(t)
        # Exhaust the independent position/perturbation law on this small sample.
        actual = p.bend(t.repeat_interleave(len(t), 0), shift.repeat(len(t), 1))
        torch.testing.assert_close(actual, expected)

    def test_single_sheet_and_schedule(self):
        net = network(
            self.x, {"size": 4, "colours": 1}, "dense", [6], [7], cg_steps=2
        )
        b = net.blocks[0]
        self.assertEqual(b.schedule(), [2])
        self.assertEqual(b.steps, [])
        self.assertEqual(sheet_priors(net, self.x, "bend", self.rng), [])
        self.assertIsNone(sheet_priors(net, self.x, "both", self.rng)[0].line)
        x = self.x
        self.assertTrue(torch.equal(net.encode(x), Block.encode(b, x)))
        clone = Learned(b.maps, b.M, "project").load(b.state())
        clone.passes, clone.cg_steps = b.passes, b.cg_steps
        torch.testing.assert_close(clone.encode(x), net.encode(x))

    def test_gradient_and_legacy(self):
        for kind in ("project", "back", "stack"):
            net = network(
                self.x, {"size": 4, "colours": 1}, "dense", [6, 3], [7, 4], encoder=kind
            )
            before = net.blocks[0].V.clone()
            train(net, self.x, 2, batch=32)
            self.assertTrue(torch.isfinite(net.encode(self.x)).all())
            self.assertGreater(float((net.blocks[0].V - before).norm()), 0.0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
