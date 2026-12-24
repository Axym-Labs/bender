"""Densities of the latent codes, fitted after the block and separate from it. A density is made from latent codes and offers

    loglik(T)             log-density of every code
    sample(n, g)          n new codes

and, if it can guide the encoder on noisy or incomplete images (blocks/block.py, encode):

    score(T)              the gradient of the log-density
    curvature(T)          a positive approximation of minus its second derivative, as a function that applies it
    preconditioner(H, s2) for the system the encoder solves

The step of the encoder is the same for every density; only these three depend on it.
"""
from .autoregressive import AutoregressiveMixture
from .gaussian import StandardNormal
from .mixture import Mixture
