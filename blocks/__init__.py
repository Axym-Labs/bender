from .block import Block, dev, fit_block
from .maps import Conv, Dense


def dense(pixels):
    """arguments of fit_block for a dense block"""
    return dict(maps=Dense(pixels), rounds=160, turned=0.5, flat=3)


def conv(size=32, colours=3, stride=4, kernel=3):
    """arguments of fit_block for a convolutional block"""
    return dict(maps=Conv(size, colours, stride, kernel), rounds=60, sample=10000, turned=0.2, flat=10)
