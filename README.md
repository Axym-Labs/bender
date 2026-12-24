# foldnet

Networks constructed forward to unfold data. The assumption is that data comes from a low-dimensional
latent space with a simple density, carried into the ambient space by a series of invertible folds
`x + relu(n·x - c) v` and added noise coordinates. A block is a folded sheet, found from the data by
regressions. A point is encoded as the nearest position on the sheet and decoded from it; without folds this
is PCA. Nothing is trained by gradients.

Requirements, progress and the handoff notes are in `../foldnet-internal/01_exploration/`; earlier code
is in `../foldnet-internal/archive/`.

## Setup

```
uv sync            # Python >= 3.11, NumPy, torch (GPU); --extra analysis for UMAPs
```

MNIST is read from `~/main/data/MNIST/raw` (the unzipped idx files); `--data` points elsewhere.

## Run

```
./run.sh run_controls.py folded                                      # sheets with known folds; --cases runs some of them
./run.sh run_controls.py foldfree                                    # fold-free data
./run.sh run_mnist.py                                                # the standard run, about 40 s
./run.sh run_mnist.py --gaussian                                     # the same on Gaussian points: no gain expected
./run.sh baseline_gradient.py 4 360                                  # gradient-trained reference
```

The standard run builds one strict block of 2,000 folds in pixel space and keeps `d` = 50 dimensions.
`--rounds` is the search budget. Run the controls before every MNIST run.

## Files

| File | Content |
|---|---|
| `fold_block.py` | The method: one strict block of a set number of folds, built forward |
| `conv_block.py` | The same block at every place of an image: two convolutions with overlapping kernels |
| `baseline_conv_gradient.py` | The convolutional block and its encoder trained by gradients |
| `run_mnist.py` | MNIST in pixel space: block against PCA |
| `run_controls.py` | Controls with known truth: folded and fold-free data |
| `sheet_controls.py` | Generator of sheets with known folds; the metric for any sequence of folds |
| `baseline_gradient.py` | The same block and the same kind of encoder, trained by gradients; also stacked blocks as encoder |
