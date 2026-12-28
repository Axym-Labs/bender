"""Nonoverlapping square patches in raster order."""


def patches(x, grid, patch, channels):
    n, p, c = grid, patch, channels
    return (
        x.reshape(len(x), c, n, p, n, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(len(x), n * n, c * p * p)
    )


def pixels(x, grid, patch, channels):
    n, p, c = grid, patch, channels
    return (
        x.reshape(len(x), n, n, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(len(x), -1)
    )
