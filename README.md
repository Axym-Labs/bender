# foldnet

Networks constructed forward to unfold data. The assumption is that data comes from a low-dimensional
latent space with a simple density, carried into the ambient space by a series of invertible folds
`x + relu(n·x - c) v`, with noise added. A block is a folded sheet, found from the data by regressions. An
image is encoded as the nearest position on the sheet (its sheet coordinates) and decoded from it; without folds this is PCA. The forward fit uses no gradients. A separate baseline trains the same sheets by backpropagation.

Requirements, progress and a description of the method (`artifacts/method_details.md`) are in
`../foldnet-internal/01_exploration/`; earlier code is in `../foldnet-internal/archive/`.

## Setup

```
uv sync            # Python >= 3.11, NumPy, torch (GPU); --extra analysis for UMAPs
```

Data is read from `~/main/data` (MNIST, CIFAR-100).

## Run

```
./run.sh run.py                                                # MNIST, dense block, about 40 s
./run.sh run.py --data cifar100 --block conv --density autoregressive   # CIFAR-100, convolutional block, about 1 min
./run.sh run.py --gaussian                                     # the same on Gaussian points: no gain expected
./run.sh controls.py folded                                    # sheets with known folds; --cases runs some of them
./run.sh controls.py foldfree                                  # data without folds
./run.sh baselines/gradient.py --data cifar100 --block conv --latent 4 --folds 500 --epochs 90
```

The projection encoder starts with a linear reading and makes one correction with one
conjugate-gradient step. This costs four directional passes per block. The earlier
six-pass schedule is available with `--passes 6 --cg_steps 2`. Saved FoldNet configurations
retain their original schedule. The gradient baseline now uses the same projection by default. Each next block receives
the corrected sheet coordinates. The `--encoder back` and `--encoder stack` controls
count learned updates with `--passes`. Use `--encoder back --priors none` for the
previous standalone gradient training setup.

### Gradient sheet priors

The gradient objective adds the following terms to the end-to-end reconstruction
error. Choose `--priors both` (default), `offset`, `bend` or `none`.

* As in the forward crease turn, each crease gets one observation of pull toward
  the center of the sheet coordinates. Its signed distance uses the local sheet
  metric, so rescaling the hinge cannot eliminate the cost.
* For stacked sheets, penalize the sensitivity of the departure from the best
  local affine map to noise propagated from earlier generative stages. This
  mirrors the intermediate-block penalty in the forward stacking experiments.
  The innermost block has no earlier stage. A one-block fit therefore uses
  only the offset prior.

Calibration on training positions is refreshed once per epoch. Perturbations
sample entire centered coordinate maps. The loss scales their covariance by the
unexplained fraction from the provisional unpenalized regression. Each local
cost is expressed as a fraction of that layer's input variation and converted
to the units of pixel error. The reference fits and positions are held fixed
while differentiating the priors. The reconstruction term still differentiates
through every projection. There is no penalty requiring discarded residuals
to be independent. Run `./run.sh baselines/test_priors.py` for focused checks.

Run the controls after every change to the method.

## Files

| File | Content |
|---|---|
| `foldnet.py` | The network: blocks and a density of the sheet coordinates, all hyperparameters (`Config`), modes of operation (encode, decode, generate, denoise, fill in, cluster, anomalies) |
| `blocks/block.py` | The method, once for both kinds of block: sheet, encoder, regressions, fit |
| `blocks/maps.py` | How weights act on images: `Dense` (one location) and `Conv` (patches, weights shared over locations) |
| `densities/` | Densities of the sheet coordinates, each with sampling and, if it can guide the encoder, its score: mixture of Gaussians, autoregressive mixture for feature maps |
| `baselines/gradient.py` | The same network (a `FoldNet`, one block or several) trained end to end by backpropagation through its forward and generative path; also stacked blocks as encoder |
| `baselines/autoencoder.py` | An ordinary convolutional autoencoder with a code of the same size |
| `baselines/pca.py` | PCA |
| `run.py` | Fit a network to MNIST or CIFAR-100 and compare it with PCA |
| `controls.py` | Controls with known truth: the assumed generative process as a network with known folds (its generative path makes the data), and data without folds |
| `data.py` | Data sets, and Gaussian points with the same covariance |
