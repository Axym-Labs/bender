"""Densities of the latent codes, fitted after the block and separate from it. A density is made from latent codes and offers

    loglik(T)             log-density of every code
    sample(n, g)          n new codes

and, if it is to help with noisy or incomplete images (foldnet.py, likeliest):

    score(T)              the gradient of the log-density
    curvature(T)          a positive approximation of minus its second derivative, as a function that applies it
    preconditioner(share, s2)  approximate inverse of share + s2 x curvature: the system solved there, on average over images

The step is the same for every density; only these three depend on it.

Mixture takes any code, a feature map as one vector; with one Gaussian it is a Gaussian with full covariance. AutoregressiveMixture needs a code with locations.
"""
from .autoregressive import AutoregressiveMixture
from .mixture import Mixture
