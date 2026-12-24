"""The network: a block (encoder and decoder) and a density of its latent codes, their hyperparameters, and what the two can be used for.

    net = FoldNet(Config.preset("conv", colours=3, size=32)).fit(X)          # X: images as rows of pixels
    net.encode(X)  net.decode(T)                                            # reduce dimensions, and back
    net.generate(100)  net.denoise(X, noise)  net.fill_in(X, known)  net.log_density(X)  net.cluster(X)

The block unfolds (encoder) and folds (decoder) and knows nothing of the density: it is fitted first, the density afterwards on the codes of the same images. Where both are needed,
as for noisy or incomplete images, they are put together here.
"""
from dataclasses import asdict, dataclass

import torch

from blocks import Block, Conv, Dense, descend, dev, fit_block
from densities import AutoregressiveMixture, Mixture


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
    points: int = 640000                # locations of images per round, as far as there are
    density: str = "mixture"            # of the codes, whichever block made them: mixture (over the whole code) or autoregressive (location by location, for codes with locations)
    components: int = 100
    seed: int = 0

    @classmethod
    def preset(cls, block, **change):
        """the standard setup of a dense or convolutional block; the density is chosen separately"""
        conv = dict(latent=4, folds=500, rounds=30); return cls(**(dict(block=block) | (conv if block == "conv" else {}) | change))


class FoldNet:
    def __init__(self, config):
        c = self.config = config; self.maps = Dense(c.colours * c.size ** 2) if c.block == "dense" else Conv(c.size, c.colours, c.patch, c.kernel); self.block = self.density = None
        assert c.latent < self.maps.patch_dim, "the code must be smaller than a patch: something has to be left for the shifts"; assert c.density == "mixture" or self.maps.locations > 1, "an autoregressive density needs a code with locations"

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
        self.block = fit_block(X, self.maps, c.latent, c.folds, c.rounds, c.points, c.seed, c.passes, c.cg_steps, report and tell); return self

    def fit_density(self, X):
        c = self.config; self.density = (AutoregressiveMixture if c.density == "autoregressive" else Mixture)(self.encode(X), c.components, seed=c.seed); return self

    # ---------------------------------------------------------------- modes of operation
    def encode(self, X, **how):
        """images -> codes. how: passes, cg_steps, if they are to differ from the configuration"""
        return self.block.encode(self.block.split(X), **how)

    def decode(self, T):
        return torch.cat([self.block.join(self.block.decode(t)[0]) for t in T.split(1000)])

    def generate(self, n, seed=0):
        return self.decode(self.density.sample(n, torch.Generator(device=dev).manual_seed(seed)))

    def likeliest(self, x, noise=0.0, known=None, passes=None, cg_steps=None):
        """The likeliest codes of maps x with noise of this variance in every pixel, or of which only some pixels are known (known: 1 or 0). The block says how a code has to move
        to come nearer to what is known of the image, the density where codes are likely; a step solves for both together."""
        B, p, s2, out = self.block, self.density, self.block.left + noise, []; pre = p.preconditioner(1.0 if known is None else float(known.mean()), s2)
        for i in range(0, len(x), 1000):
            a, m = x[i:i + 1000], 1.0 if known is None else known[i:i + 1000]; t = B.reading(a, m, noise)
            for cg in B.schedule(passes, cg_steps):
                y, on = B.decode(t); bend = p.curvature(t); t = t + descend(lambda d: B.back(B.slope(d, on) * m, on) + s2 * bend(d), B.back((a - y) * m, on) + s2 * p.score(t), cg, pre)
            out.append(t)
        return torch.cat(out)

    def denoise(self, X, noise, **how):
        """noise: its variance per pixel"""
        return self.decode(self.likeliest(self.block.split(X), noise, **how))

    def fill_in(self, X, known, **how):
        """known: true for the pixels to go by, for every image; the others are replaced"""
        return torch.where(known, X, self.decode(self.likeliest(self.block.split(X), known=self.maps.split(known.float()), **how)))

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
