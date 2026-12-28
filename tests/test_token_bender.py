import unittest

import torch

from blocks.token import TokenBENDER, TokenSheet


class TokenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TokenBENDER(6, 1, 3, (6, 3), hidden=16, heads=2, width=3).double()
        self.x = torch.randn(15, 36, dtype=torch.float64)
        self.model.initialize(self.x)
        with torch.no_grad():
            for block in self.model.blocks:
                block.context.out.weight.mul_(50)
                block.context.position.normal_()
                block.axes.add_(0.1 * torch.randn_like(block.axes))

    def test_inverse(self):
        net, x = self.model, self.x
        torch.testing.assert_close(net.pixels(net.patches(x)), x)
        z = x[:, : net.latent]
        torch.testing.assert_close(net.encode(net.decode(z)), z)
        layer = net.blocks[0]
        u = net.patches(x)
        torch.testing.assert_close(layer.shear(layer.shear(u), inverse=True), u)
        jj = torch.autograd.functional.jacobian(layer.shear, u[:1]).reshape(36, 36)
        torch.testing.assert_close(jj.det(), jj.new_ones(()))
        self.assertGreater(jj[:9, 9:].abs().max().item(), 1e-4)

    def test_differentials(self):
        layer = self.model.blocks[0]
        u = self.model.patches(self.x)
        t = u[..., :6].requires_grad_()
        h, state = layer.context(t)
        p = torch.randn_like(t)
        _, expected = torch.autograd.functional.jvp(lambda v: layer.context(v)[0], t, p)
        torch.testing.assert_close(layer.context.push(p, state), expected)
        (adjoint,) = torch.autograd.grad(h, t, u)
        torch.testing.assert_close(layer.context.pull(u, state), adjoint)

    def test_joint_projection(self):
        layer = self.model.blocks[0]
        x = self.model.patches(self.x[:1])
        q = layer.frame()
        t = (x - layer.center) @ q
        j = torch.autograd.functional.jacobian(layer.decode, t).reshape(36, 24)
        u = j.T @ (x - layer.decode(t)).flatten()
        alpha = u.square().sum() / (j @ u).square().sum()
        torch.testing.assert_close(layer.encode(x), t + alpha * u.view_as(t))

    def test_flat_sheet(self):
        # Without a bend the block is an ordinary orthogonal projection.
        layer = self.model.blocks[0]
        with torch.no_grad():
            layer.context.out.weight.zero_()
        x = self.model.patches(self.x)
        q = layer.frame()
        t = layer.encode(x)
        torch.testing.assert_close(t, (x - layer.center) @ q)
        torch.testing.assert_close(layer.decode(t), layer.center + t @ q.T)

    def test_training_path(self):
        z, r = self.model(self.x, 3)
        torch.testing.assert_close(self.model.decode(z[:3]), r)
        (r - self.x[:3]).square().mean().backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().max().item(), 0)

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            TokenSheet(4, 3, 3)


if __name__ == "__main__":
    unittest.main()
