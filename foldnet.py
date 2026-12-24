"""The network: a block (encoder and decoder) and a density of its latent codes, their hyperparameters, and what the two can be used for.

    net = FoldNet(Config.preset("conv", colours=3, size=32)).fit(X)          # X: images as rows of pixels
    net.encode(X)  net.decode(T)                                            # reduce dimensions, and back
    net.generate(100)  net.denoise(X, noise)  net.fill_in(X, known)  net.log_density(X)  net.cluster(X)

The block does not depend on the density: it is fitted first, the density afterwards on the codes of the same images.
"""
from dataclasses import asdict, dataclass

import torch

from blocks import Block, Conv, Dense, dev, fit_block
from densities import AutoregressiveMixture, Mixture, StandardNormal


@dataclass
class Config:
    colours: int                        # of the images, which are size x size
    size: int
    block: str = "dense"                # dense, or conv: patches of patch x patch pixels, kernels over kernel x kernel locations
    patch: int = 4
    kernel: int = 3
    latent: int = 50                    # channels of the code, per location (dense: in all)
    folds: int = 2000
    passes: int = 6                     # through the block, in the encoder; a multiple of 2 + 2 cg_steps
    cg_steps: int = 2
    rounds: int = 160                   # of the fit: the search budget
    flat: int = 3                       # rounds before the folds are added
    sample: int | None = None           # images per round; None: all
    turned: float = 0.5                 # share of them used to turn the creases
    density: str = "mixture"            # mixture (over the whole code) or autoregressive (over a feature map, location by location)
    components: int = 100
    prior: str = "standard"             # what the encoder assumes of the codes of noisy or incomplete images: standard (independent), gaussian (the density with one Gaussian), density
    seed: int = 0

    @classmethod
    def preset(cls, block, **change):
        """the standard setup of a dense or convolutional block"""
        conv = dict(latent=4, folds=500, rounds=60, flat=10, sample=10000, turned=0.2, density="autoregressive", prior="density"); return cls(**(dict(block=block) | (conv if block == "conv" else {}) | change))


class FoldNet:
    def __init__(self, config):
        c = self.config = config; self.maps = Dense(c.colours * c.size ** 2) if c.block == "dense" else Conv(c.size, c.colours, c.patch, c.kernel); self.block = self.density = self.prior = None
        assert c.latent < self.maps.patch_dim, "the code must be smaller than a patch: something has to be left for the shifts"

    @property
    def code_size(self):
        """numbers per image"""
        return self.config.latent * self.maps.locations

    # ---------------------------------------------------------------- fitting
    def fit(self, X, report=None):
        """report(round, network) is called after every round"""
        self.fit_block(X, report); self.fit_density(X); return self

    def fit_block(self, X, report=None):
        c = self.config
        def tell(r, B):
            self.block = B; report(r, self)
        self.block = fit_block(X, self.maps, c.latent, c.folds, c.rounds, c.sample, c.turned, c.flat, c.seed, c.passes, c.cg_steps, report and tell); return self

    def fit_density(self, X):
        c, T = self.config, self.encode(X); kind = AutoregressiveMixture if c.density == "autoregressive" else Mixture; self.density = kind(T, c.components, seed=c.seed)
        self.prior = dict(standard=lambda: StandardNormal(T), gaussian=lambda: kind(T, 1), density=lambda: self.density)[c.prior](); return self

    # ---------------------------------------------------------------- modes of operation
    def encode(self, X, **how):
        """images -> codes. how: passes, cg_steps, if they are to differ from the configuration"""
        return self.block.encode(self.block.split(X), **how)

    def decode(self, T):
        return torch.cat([self.block.join(self.block.decode(t)[0]) for t in T.split(1000)])

    def generate(self, n, seed=0):
        return self.decode(self.density.sample(n, torch.Generator(device=dev).manual_seed(seed)))

    def denoise(self, X, noise, **how):
        """noise: its variance per pixel"""
        return self.decode(self.block.encode(self.block.split(X), noise=noise, prior=self.prior, **how))

    def fill_in(self, X, known, **how):
        """known: true for the pixels to go by, for every image; the others are replaced"""
        k = self.maps.split(known.float()); return torch.where(known, X, self.decode(self.block.encode(self.block.split(X) * k, known=k, prior=self.prior, **how)))

    def log_density(self, X):
        """of the codes; low for anomalies"""
        return self.density.loglik(self.encode(X))

    def cluster(self, X):
        """the Gaussian of the mixture each image most likely belongs to"""
        return self.density.parts(self.encode(X)).argmax(1)

    def error(self, X, **how):
        """share of the variance of the images X that is lost by encoding and decoding them"""
        return self.block.error(X, **how)

    # ---------------------------------------------------------------- saving
    def save(self, path):
        torch.save(dict(config=asdict(self.config), block=self.block.state()), path)

    @classmethod
    def load(cls, path):
        """without the density: call fit_density"""
        s = torch.load(path); net = cls(Config(**s["config"])); c = net.config; net.block = Block(net.maps, c.latent, c.seed, c.passes, c.cg_steps).load(s["block"]); return net
