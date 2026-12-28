"""Unrestricted source-coordinate bends. No ambient inverse, frame or orthogonal projection."""

import torch

from bender import BENDER
from blocks import Block, Conv


class Free(Block):
    fields = ("b", "L", "N", "c", "V")

    def __init__(self, m, d, state, local_steps=1):
        if local_steps < 1:
            raise ValueError("At least one local update is required")
        super().__init__(m, d, passes=4 * local_steps)
        for k in self.fields:
            setattr(self, k, state[k].detach().clone())
        self.local_steps = local_steps
        self.sheet()

    def parameters(self):
        return [getattr(self, k).requires_grad_() for k in self.fields]

    def state(self):
        return {k: getattr(self, k).detach() for k in self.fields}

    def sheet(self):
        # Warm start at the local flat regression. Project on the whole nonlinear map next.
        a = self.L[self.maps.window // 2]
        gram = a @ a.T
        ridge = 1.0e-5 * gram.diagonal().mean().detach().clamp_min(1.0e-6)
        self.read = torch.linalg.solve_ex(
            gram + ridge * torch.eye(len(a), device=a.device, dtype=a.dtype), a
        ).result.T
        return self

    def coordinates(self, x):
        """Regularized estimate from the center of the linear skip."""
        return super().coordinates(x)

    def fold(self, *args, **kwargs):
        raise NotImplementedError("No ambient shear is defined.")

    unfold = fold


class Readout(Free):
    """Estimate the conditional mean from the block's own source measurements."""

    fields = (*Free.fields, "read", "C")

    def __init__(self, m, d, state):
        super().__init__(m, d, state)
        self.local_steps = 0

    def sheet(self):
        # Both maps are fitted directly. There is no inverse to refresh.
        return self

    def encode(self, x, passes=None, cg_steps=None):
        if passes is not None or cg_steps is not None:
            raise ValueError("A feedforward estimate has no projection iterations.")
        r = self.coordinates(x)
        return r + self.maps.apply(self.activations(r)[0], self.C)

    @classmethod
    def from_initial(cls, b):
        state = {k: getattr(b, k) for k in Free.fields}
        state["read"] = b.read
        state["C"] = b.V.new_zeros(b.maps.window, b.folds, b.M)
        return cls(b.maps, b.M, state)


class TiedReadout(Readout):
    """Estimate the part of the linear read contributed by the bend."""

    fields = (*Free.fields, "read")

    def sheet(self):
        # Precompute the product once per change of parameters.
        self.C = -(self.V @ self.read)
        return self


def linearized(net, z):
    states = []
    y = z
    for b in reversed(net.blocks):
        t = y.reshape(-1, b.M, b.maps.G, b.maps.G) if isinstance(b.maps, Conv) else y
        y, on = b.decode(t)
        states.append((b, t.shape, on))
        y = b.join(y)

    def push(d):
        for b, shape, on in states:
            d = b.join(b.slope(d.reshape(shape), on))
        return d

    def pull(r):
        for b, _, on in reversed(states):
            r = b.back(b.split(r), on).flatten(1)
        return r

    return y, push, pull


def step(net, z, x):
    # One CG step on the full pulled-back information J^T J at a single cell.
    y, push, pull = linearized(net, z)
    g = pull(x - y)
    u = push(g)
    alpha = g.square().sum(1, keepdim=True) / u.square().sum(1, keepdim=True).clamp_min(
        1.0e-20
    )
    return z + alpha * g


class SourceNet(BENDER):
    """Gradient experiment with a flat final code and no ambient inverse."""

    def __init__(self, config, blocks, joint_steps=0):
        super().__init__(config)
        if joint_steps < 0:
            raise ValueError("Negative number of joint steps")
        self.blocks = blocks
        self.joint_steps = joint_steps

    def encode(self, x, **how):
        z = super().encode(x, **how)
        for _ in range(self.joint_steps):
            z = step(self, z, x.flatten(1))
        return z

    def checkpoint(self):
        return {
            "source_blocks": [b.state() for b in self.blocks],
            "local_steps": self.blocks[0].local_steps,
            "joint_steps": self.joint_steps,
            "tied": isinstance(self.blocks[0], TiedReadout),
        }

    def save(self, path):
        torch.save(self.checkpoint(), path)

    @classmethod
    def from_initial(cls, config, blocks, local_steps=0, joint_steps=0, *, tied=False):
        if local_steps == 0:
            reader = TiedReadout if tied else Readout
            return cls(config, [reader.from_initial(b) for b in blocks], joint_steps)
        if tied:
            raise ValueError("The tied readout requires a feedforward estimate")
        return cls(
            config,
            [
                Free(b.maps, b.M, {k: getattr(b, k) for k in Free.fields}, local_steps)
                for b in blocks
            ],
            joint_steps,
        )

    @classmethod
    def restore(cls, config, layers, state):
        reader = TiedReadout if state.get("tied", False) else Readout
        blocks = [
            reader(m, d, w)
            if state["local_steps"] == 0
            else Free(m, d, w, state["local_steps"])
            for (m, d, _), w in zip(layers, state["source_blocks"], strict=True)
        ]
        return cls(config, blocks, state["joint_steps"])
