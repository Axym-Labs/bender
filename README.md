# foldnet

Networks constructed forward to unfold data. The assumption is that data comes from a low-dimensional
latent space with a simple density, carried into the ambient space by a series of invertible folds
`x + relu(n·x - c) v` and added noise coordinates. A block finds those folds from statistics of the
data and undoes them; PCA on top removes the noise coordinates. Nothing is trained end to end.

Requirements, progress and the handoff notes are in `../foldnet-internal/01_exploration/`.

## Setup

```
uv sync            # Python >= 3.11, NumPy, SciPy; gcc is needed for kinkc.c
```

`data/mnist/` (not tracked) holds the unzipped MNIST files `train-images.idx3-ubyte` and
`t10k-images.idx3-ubyte`.

## Run

```
./run.sh run_controls.py folded                                       # known folds, about 8 min
./run.sh run_controls.py foldfree                                     # fold-free data, about 4 min
./run.sh run_mnist.py data/mnist --flat 50 --layers 40 --save d50.pkl # about 14 min on 2 cores
./run.sh mnist_unfold.py data/mnist --flat 50                         # gradient-trained baseline
```

Run the controls before every MNIST run. `--quick` runs the first case of each control only.

## Files

| File | Content |
|---|---|
| `fold_layers.py` | Main code: `peel_layers`, `one_block`, and `peel_free` for overhanging sheets |
| `kinkc.c` | The crease statistic in C, compiled on first import |
| `fold_slices.py` | `refold`, `reconstruction_error` (the metric), `whitener`, `crease_profile`, and the older one-fold-per-round methods |
| `sheet_controls.py` | Generators for sheets with known folds, including overhanging ones |
| `run_mnist.py` | MNIST: fold layers + PCA against plain PCA |
| `run_controls.py` | Folded, fold-free and overhanging controls |
| `mnist_unfold.py` | Gradient-trained single layer, the baseline |
| `fold_unscramble_samples.py` | Gradient-trained layer on synthetic data, one shift direction |
| `fold_peel_samples.py` | Geometric peeling for low sheet dimension; imported by `fold_slices.py` |
