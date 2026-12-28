"""Densities of the sheet coordinates, fitted after the block and separate from it. A density is made from sheet coordinates and offers

    loglik(T)             log-density of the sheet coordinates of every image
    sample(n, g)          sheet coordinates of n new images

and, if it is to help with noisy or incomplete images (bender.py, likeliest):

    score(T)              the gradient of the log-density
    curvature(T)          a positive approximation of minus its second derivative, as a function that applies it
    preconditioner(share, s2)  approximate inverse of share + s2 x curvature: the system solved there, on average over images

The step is the same for every density; only these three depend on it.

Mixture takes any sheet coordinates, a feature map as one vector; with one Gaussian it is a Gaussian with full covariance. AutoregressiveMixture needs sheet coordinates with locations.
"""

from .autoregressive import AutoregressiveMixture
from .mixture import Mixture

__all__ = ["AutoregressiveMixture", "Mixture"]
