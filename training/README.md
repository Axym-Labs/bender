# Training options for BENDER stacks

Run the commands below from the repository root. The prior switches apply to `./run.sh gradient`.

## Gradient sheet priors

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

Reference statistics on training positions are refreshed once per epoch. Perturbations
sample entire centered coordinate maps. The loss scales their covariance by the
unexplained fraction from the provisional unpenalized regression. Each local
cost is expressed as a fraction of that layer's input variation and converted
to the units of pixel error. The reference fits and positions are held fixed
while differentiating the priors. The reconstruction term still differentiates
through every projection. There is no penalty requiring discarded residuals
to be independent. Run `./run.sh -m unittest tests.test_priors` for focused checks.

## Optional paired views

Use two unlabeled views of each example to favor content shared across views.
The data-specific callable `views(batch)` returns two tensors in the same units
and shape as the input. See [paired.py](paired.py) for both fitting rules.

```python
from training.gradient import train
from training.paired import PairedLoss

# X is the fitting split, with one flattened image per row.
forward_net.fit_block(X, pairs=views(X), strength=1.0)
train(
    gradient_net,
    X,
    epochs=60,
    objective=PairedLoss(X, views, strength=0.02, whiten=True),
)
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
from training.gradient import train
from training.residual import ResidualSchedule

objective = ResidualSchedule(net, x, views, 0.02, whiten=True, end=0.25)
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

extended, spectrum = residual_rank(block, x, extra=4, decay=0.98)
t = extended.encode(block.split(x))
reconstruction = block.join(extended.decode(t))
```

Use `price=...` in place of `extra` to retain residual eigenvalues above
that threshold. The experimental `price="noise"` assumes isotropic noise
and a noise-dominated median eigenvalue. Neither condition is guaranteed.
Run `./run.sh -m unittest tests.test_residual` for focused checks.
