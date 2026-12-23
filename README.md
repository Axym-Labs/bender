# foldnet

Networks constructed forward to unfold data. The assumption is that data comes from a low-dimensional
latent space with a simple density, carried into the ambient space by a series of invertible folds
`x + relu(n·x - c) v` and added noise coordinates. A block finds those folds from statistics of the
data and undoes them; PCA on top removes the noise coordinates. Nothing is trained end to end.

Requirements, progress and the handoff notes are in `../foldnet-internal/01_exploration/`.

## Setup

```
uv sync --extra baselines   # Python >= 3.11, NumPy, SciPy, torch; gcc is needed for kinkc.c
```

`data/mnist/` (not tracked) holds the unzipped MNIST files `train-images.idx3-ubyte` and
`t10k-images.idx3-ubyte`.

## Run

```
./run.sh run_controls.py folded --block --budget 4       # known folds, strict block, seconds
./run.sh run_controls.py foldfree --block                # fold-free data
./run.sh run_mnist.py data/mnist --flat 50 --folds 2000 --budget 1   # the standard run, about 1 min on the GPU
./run.sh baseline_gradient.py data/mnist --flat 50 --units 2000      # gradient-trained reference
```

The standard run builds one strict block of 2,000 folds in pixel space with `d` = 50. `--budget` is the
search budget: climbs per kept fold. The block code (`fold_block.py`) and the references need torch
(`uv sync --extra baselines`). `run_mnist.py --method layers` and `run_controls.py` without `--block` run
the earlier CPU method (`peel_layers`).

## Files

| File | Content |
|---|---|
| `fold_block.py` | Main code: one strict block of a set number of folds, built directly, on the GPU |
| `fold_layers.py` | Earlier CPU method: `peel_layers`, `one_block`, and `peel_free` for overhanging sheets |
| `kinkc.c` | The crease statistic in C, compiled on first import |
| `fold_slices.py` | `refold`, `reconstruction_error` (the metric), `whitener`, `crease_profile`, and the older one-fold-per-round methods |
| `sheet_controls.py` | Generators for sheets with known folds, including overhanging ones |
| `run_mnist.py` | MNIST in pixel space: block + PCA against plain PCA |
| `run_controls.py` | Folded, fold-free and overhanging controls |
| `baseline_gradient.py` | Gradient-trained layer of the same architecture in pixel space, the reference |
| `mnist_unfold.py` | Earlier gradient-trained single layer (NumPy, top 100 principal components) |
| `fold_unscramble_samples.py` | Gradient-trained layer on synthetic data, one shift direction |
| `fold_peel_samples.py` | Geometric peeling for low sheet dimension; imported by `fold_slices.py` |
