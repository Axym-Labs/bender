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

### Optional paired views

Use two unlabeled views of each example to favor content shared across views.
The data-specific callable `views(batch)` returns two tensors in the same units
and shape as the input. See [paired.py](paired.py) for both fitting rules.

```python
from baselines.gradient import train
from paired import PairedLoss

# X is the fitting split, with one flattened image per row.
forward_net.fit_block(X, pairs=views(X), strength=1.0)
train(gradient_net, X, epochs=60, objective=PairedLoss(X, views, strength=0.02, whiten=True))
```

The forward fit chooses an orthonormal normal subspace once per block by
balancing the variance explained by a linear decoder and agreement between
standardized paired readings. For convolutions the two locations are sampled
independently within each pair, so the cross moment uses pooled channels.
The sheet shifts remain perpendicular to that subspace. Omit `pairs` for the
usual fit. Giving pairs with zero strength fixes the subspace at pooled PCA.

The gradient fit reconstructs the first view and scores the partner among
the other views using the standardized latent coordinates. Its strength is
relative to training image variance. By default the loss standardizes each
coordinate. With `whiten=True` the partner score also removes correlations
within the batch. Use more views than latent coordinates in that case, e.g.
256 pairs for a 256-dimensional latent. The decoder always sees the unchanged
latent. These strengths refer to different
objectives. Neither changes the code size or adds inference parameters.
## Optional residual coordinates

For gradient training, `ResidualSchedule` carries a fraction of each
reconstruction residual past the deeper blocks. A learned linear shear
mixes it into the coordinates passed inward and subtracts it on return.
With `end=.25` this path vanishes a quarter of the way through training.
Only the original hard sheet model is used for evaluation and saving.

```python
from baselines.gradient import train
from baselines.residual import ResidualSchedule

objective = ResidualSchedule(net, x, views, .02, whiten=True, end=.25)
train(net, x, 60, objective=objective, extra_parameters=objective.mix)
```

For a forward-fitted block, extra straight directions can explain variation
left after projection without adding inputs to the hinges. Supply flat
training examples at this block's input. Choose a fixed number of extra
directions or a price per direction in local squared-error units. The
covariance is accumulated online with retention `decay` per batch.
This standalone extension has a map-in, map-out API and does not change
the block, its saved state, or the density fitted to the original code.

```python
from blocks.residual_rank import residual_rank

extended, spectrum = residual_rank(block, x, extra=4, decay=.98)
t = extended.encode(block.split(x))
reconstruction = block.join(extended.decode(t))
```

Use `price=...` in place of `extra` to retain residual eigenvalues above
that threshold. The experimental `price="noise"` assumes isotropic noise
and a noise-dominated median eigenvalue. Neither condition is guaranteed.
See `../foldnet-internal/01_exploration/artifacts/bridge/` for the
CIFAR-100 comparison. Run `./run.sh baselines/test_residual.py` for focused checks.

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
