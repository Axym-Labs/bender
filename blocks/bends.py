"""Bends in row-vector notation. The displacement may be nonlinear in all readings."""

import torch


class Shear:
    """x -> x + phi(x @ N - c) @ V, with V @ N = 0.

    phi may mix readings and need not be continuous or invertible. It must
    return the same finite displacement features on a repeated evaluation.
    Parameters are fixed for the lifetime of a transform and its inverse.
    """

    def __init__(self, N, c, V, phi=torch.relu):
        if (
            N.ndim != 2
            or V.ndim != 2
            or V.size(1) != N.size(0)
            or c.shape != (N.size(1),)
        ):
            raise ValueError("Check the dimensions of the readings and shifts")
        if not torch.allclose(V @ N, N.new_zeros(V.size(0), N.size(1)), atol=1e-6):
            raise ValueError("Every displacement must leave every reading unchanged")
        self.N, self.c, self.V, self.phi = N, c, V, phi

    def shift(self, x):
        return self.phi(x @ self.N - self.c) @ self.V

    def __call__(self, x):
        return x + self.shift(x)

    def inverse(self, y):
        return y - self.shift(y)


def relu(s):
    slope = (s > 0).to(s.dtype)
    return s * slope, slope


def tanh(s):
    h = s.tanh()
    return h, 1 - h.square()


def softplus(s):
    return torch.nn.functional.softplus(s), torch.sigmoid(s)


# Each function returns elementwise values and the matching local derivative.
# Only ReLU uses positive homogeneity in the forward fit.
ACTIVATIONS = {"relu": relu, "tanh": tanh, "softplus": softplus}
