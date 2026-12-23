# foldnet

Networks constructed forward to unfold data. The assumption is that data comes from a low-dimensional
latent space with a simple density, carried into the ambient space by a series of invertible folds
`x + relu(n·x - c) v` and added noise coordinates. A block finds those folds from statistics of the
data and undoes them; PCA on top removes the noise coordinates. Nothing is trained end to end.

Requirements, progress and the handoff notes are in `../foldnet-internal/01_exploration/`; earlier code
is in `../foldnet-internal/archive/`.

## Setup

```
uv sync            # Python >= 3.11, NumPy, torch (GPU)
```

MNIST is read from `~/main/data/MNIST/raw` (the unzipped idx files); `--data` points elsewhere.

## Run

```
./run.sh run_controls.py folded                                      # sheets with known folds; --cases runs some of them
./run.sh run_controls.py foldfree                                    # fold-free data
./run.sh run_mnist.py --flat 50 --folds 2000 --budget 80             # the standard run, about 20 s
./run.sh baseline_gradient.py --flat 50 --units 2000                 # gradient-trained reference
```

The standard run builds one strict block of 2,000 folds in pixel space and keeps `d` = 50 dimensions.
`--budget` is the search budget: the number of steps, each of which turns all creases and refits all shifts by regression. `--updates` is how often the normal and shift
subspaces are re-estimated from the folds (in every 4th step by default; 0 stays at PCA's directions).
Run the controls before every MNIST run.

## Files

| File | Content |
|---|---|
| `fold_block.py` | The method: one strict block of a set number of folds, built forward |
| `run_mnist.py` | MNIST in pixel space: block + PCA against plain PCA |
| `run_controls.py` | Controls with known truth: folded and fold-free data |
| `sheet_controls.py` | Generator of sheets with known folds; the metric for any sequence of folds |
| `baseline_gradient.py` | Gradient-trained layer of the same architecture, the reference |
