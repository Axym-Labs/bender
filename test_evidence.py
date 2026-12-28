"""Numerical checks for the unrestricted Gaussian likelihood update."""

import unittest

import torch
from torch import nn

from baselines import comparison, vision
from blocks.evidence import correct, prepare_decoder


class Evidence(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(781)

    def test_singular_observation(self):
        # The last two coordinates are entirely unconstrained.
        m = nn.Linear(4, 2, bias=False).double()
        with torch.no_grad():
            m.weight.copy_(torch.eye(2, 4))
        z = torch.randn(6, 4, dtype=torch.float64)
        x = torch.randn(6, 2, dtype=torch.float64)
        with torch.no_grad():
            out = correct(m, z, x)
        torch.testing.assert_close(out, torch.cat([x, z[:, 2:]], 1))
        self.assertFalse(out.requires_grad)
        self.assertFalse(z.requires_grad)

    def test_score_and_derivatives(self):
        net = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3)).double()
        z = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
        x = torch.randn(3, 3, dtype=torch.float64)
        r = x - net(z)
        J = torch.stack(
            [torch.autograd.functional.jacobian(net, a, create_graph=True) for a in z]
        )
        g = J.mT @ r.unsqueeze(-1)
        expected = z + g.squeeze(-1) * (g.square().sum(1) / (J @ g).square().sum(1))
        actual = correct(net, z, x)
        torch.testing.assert_close(expected, actual)
        variables = [z, *net.parameters()]
        for u, v in zip(
            torch.autograd.grad(expected.sum(), variables),
            torch.autograd.grad(actual.sum(), variables),
            strict=True,
        ):
            torch.testing.assert_close(u, v)

    def test_relu_and_gelu_replay(self):
        for mod in (vision, comparison):
            for m in (mod.Encoder(), mod.Decoder()):
                self.assertTrue(any(isinstance(b, nn.ReLU) for b in m.modules()))
                self.assertFalse(any(isinstance(b, nn.GELU) for b in m.modules()))
                names = list(m.state_dict())
                comparison.legacy_gelu(m)
                self.assertEqual(list(m.state_dict()), names)
                self.assertFalse(any(isinstance(b, nn.ReLU) for b in m.modules()))

    def test_frame(self):
        net = prepare_decoder(
            nn.Sequential(
                nn.Unflatten(1, (2, 2, 2)),
                nn.BatchNorm2d(2),
                nn.ReLU(),
                nn.Conv2d(2, 1, 1),
            )
        )
        x = torch.randn(5, 1, 2, 2)
        z = torch.randn(5, 8, requires_grad=True)
        out = correct(net, z, x)
        self.assertEqual(net[1].num_batches_tracked.item(), 0)
        net(out).square().mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(net[1].num_batches_tracked.item(), 1)
        with torch.no_grad():
            net.eval()
            torch.testing.assert_close(
                correct(net, z, x)[:1], correct(net, z[:1], x[:1])
            )

    def test_attention(self):
        b = vision.Block(64).double()
        z = torch.randn(2, 4, 64, dtype=torch.float64)
        y = b(z)
        b.condition_only = True
        q, k, v = b.qkv(b.norm(z)).reshape(2, 4, 3, 64).unbind(2)
        attention = b.proj(torch.softmax(q @ k.mT / 8, dim=-1) @ v)
        torch.testing.assert_close(y - b(z), attention)

    def test_wide_patch(self):
        from blocks import Conv, dev
        from blocks.source import Free

        # A patch contains only four numbers, while the sheet has eight fields.
        m = Conv(4, 1, 2, kernel=1)
        w = torch.cat([torch.eye(4, device=dev), torch.zeros(4, 4, device=dev)])
        state = {
            "b": w[0] * 0,
            "L": w[None],
            "N": w[None],
            "c": w[0] * 0,
            "V": torch.eye(4, device=dev)[None],
        }
        b = Free(m, 8, state)
        x = torch.randn(5, 16, device=dev)
        z = b.encode(b.split(x))
        self.assertEqual(z.shape, (5, 8, 2, 2))
        torch.testing.assert_close(b.join(b.decode(z)[0]), x, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(z[:, 4:], torch.zeros_like(z[:, 4:]))

    def test_clean_frame(self):
        from evidence_experiment import calibrate

        net = nn.Sequential(nn.BatchNorm2d(3, momentum=0.27), nn.ReLU())
        x = torch.randn(512, 3, 2, 2) + 2
        w = net[0].weight.clone()
        calibrate(net, x)
        self.assertEqual(net[0].momentum, 0.27)
        self.assertFalse(net[0].training)
        torch.testing.assert_close(net[0].weight, w)
        torch.testing.assert_close(net[0].running_mean, x.mean((0, 2, 3)))
        torch.testing.assert_close(net(x[:1]), net(x)[:1])

    def test_composed_sheet(self):
        from bender import Config
        from blocks import Conv, Dense, dev
        from blocks.source import Free, SourceNet, linearized, step

        layers = [(Conv(4, 1, 2), 3, 5), (Dense(12), 4, 7)]

        def rand(*shape):
            return torch.randn(*shape, device=dev) * 0.3

        blocks = []
        for m, d, k in layers:
            p = m.patch_dim
            w = m.window
            state = {
                "b": rand(p),
                "L": rand(w, d, p),
                "N": rand(w, d, k),
                "c": rand(k),
                "V": rand(w, k, p),
            }
            blocks.append(Free(m, d, state, 2))
        cfg = Config(1, 4, latent=4)
        net = SourceNet(cfg, blocks, 1)
        z = rand(7, 4).requires_grad_()
        d = rand(7, 4)
        x = rand(7, 16)
        y, push, pull = linearized(net, z)
        ref, jd = torch.autograd.functional.jvp(net.decode, z, d)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(push(d), jd)
        torch.testing.assert_close(pull(x), torch.autograd.grad(net.decode(z), z, x)[0])
        torch.testing.assert_close(step(net, z, x), correct(Decoder(net), z, x))
        reloaded = SourceNet.restore(cfg, layers, net.checkpoint())
        torch.testing.assert_close(reloaded.encode(x), net.encode(x))
        self.assertEqual(reloaded.joint_steps, 1)
        self.assertEqual(reloaded.blocks[0].local_steps, 2)


class Decoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z):
        return self.net.decode(z)
