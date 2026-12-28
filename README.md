# BENDER

**Autoencoders derived from a generative model of bent sheets**

[Research update](https://axym.org/work/bender/) · [Geometry and admissible nonlinearities](GEOMETRY.md) · [Code](https://github.com/Axym-Labs/bender)

The [source-coordinate model](SOURCE_BENDS.md) treats bends as
simultaneous preferences for a shared displacement. It supports
[feedforward estimation](#feedforward-source-bends) without an inverse.
The released experiments below use the original special case.

Suppose a low-dimensional distribution is embedded in successively larger
spaces. Each stage adds transverse variation and bends the result while
preserving certain linear readings. A residual decoder implements these
operations. Its inverse on a noiseless sheet is explicit. For an observation
off the sheet, the encoder takes a local step towards its closest point.
Each subsequent block receives the corrected coordinates.

Fit the same type of decoder either by **forward construction** (local
regressions without end-to-end backpropagation) or by **gradient training**
through the encoder and decoder. Once fitted, the model can reduce
dimension, reconstruct, sample, and infer missing values. A density of
codes also supports clustering and anomaly scoring.

## Setup

Use Python 3.11 or later and a CUDA GPU for the image experiments.
The small unit tests also run on CPU.

```bash
uv sync
./run.sh -m unittest discover
# Additional dependencies for Inception FID and the token experiments
uv pip install pytorch-fid==0.3.0 pillow
```

Set `BENDER_DATA` to a data directory (default `~/main/data`).
Place the four uncompressed MNIST IDX files in `MNIST/raw/` and the
official CIFAR-100 Python files in `cifar-100/cifar-100-python/`
under that directory. Only load trusted dataset archives and checkpoints.

## Four-block experiments

The small configuration uses three shared 2×2 patch stages with 3×3
kernels, followed by a dense block with a nonlinear branch. The code
has 256 coordinates. Channel caps of 6, 12 and 24 adapt to grayscale
by the same strict bound at each block. MNIST is zero padded to 32×32.
The wide gradient comparison uses caps of 10, 36 and 128.

```bash
for dataset in mnist cifar100; do
    for fit in forward gradient; do
        stem="outputs/$dataset-$fit"
        ./run.sh experiment.py "$dataset" "$fit" --out "$stem"
        ./run.sh evaluate.py "$dataset" "$stem.pt" --test --out "$stem-test"
    done
done
```

Use `paired` in place of `forward` for the optional local paired prior.
Add `--wide` to **both** commands for the 100-epoch gradient comparison.
The gradient loss defaults to squared error with a whitened partner loss
at weight 0.02. Use `--l1` or `--weight` on the training command for the
loss comparisons. Training reports validation scores. Evaluation defaults
to validation and writes JSON plus a tensor file of example images.

Run `./run.sh linear_controls.py --test --out outputs/controls.json` for
a global PCA reference and the initial gradient stacks on both datasets.
The 8-NN readout uses cosine distance after training-set whitening. The
relative error is squared pixel error divided by total centered pixel
variation. Evaluation also reports the error after clipping reconstructed
pixels to [0, 1] for comparisons with bounded image decoders. Sampling fits a separate unconditional flow on the frozen
codes. For CIFAR-100, the evaluation uses the 2,048 Inception features of
`pytorch-fid`. The first run downloads its weights. MNIST uses the
penultimate activations of a digit classifier trained only for evaluation.
Distances in those two feature spaces have different units. MNIST also
uses a Gaussian mixture for the latent modes. Set `--updates 0` to skip
the flow. The encoder and decoder stay fixed during all evaluations.

## Feedforward source bends

[Derivation and scope](SOURCE_BENDS.md). To drop the invertibility
constraint on the compact gradient model, use

```bash
./run.sh experiment.py cifar100 gradient --free --epochs 10 --out outputs/free
./run.sh evaluate.py cifar100 outputs/free.pt --updates 5000 --out outputs/free-val
```

The compact `--free` model estimates the source in one feedforward pass,
sharing scalar measurements with the generator. Add `--tied` to reuse
the displacement weights as well, or `--bf16` for mixed precision on
the feedforward encoder and decoder. Use `--local-steps 1`
or `--local-steps 2` to reproduce the earlier local projection controls.
Add `--joint-steps 1` to test an extra whole-generator correction.
Evaluation reads the solver settings from the checkpoint.

Run the conditional-attention variant for 30 epochs with 5,000 flow
updates on CIFAR-100 validation. The first command supplies all 256
coordinates to the training head. The second isolates the historical
224-coordinate head. The third reproduces the earlier solver control.

```bash
./run.sh evidence_experiment.py vit --condition-only --out outputs/feedforward
./run.sh evidence_experiment.py vit --condition-only --pooled-only --out outputs/pooled
./run.sh evidence_experiment.py vit --condition-only --solver --pooled-only --out outputs/solver
```

Use `--source-regression` to fit the encoder to known generated positions
during training as an auxiliary estimation objective. This adds an encoder
call during training and leaves inference unchanged.

With direct attention or the CNN and no solver or source regression, this graph coincides
with the matching vision autoencoder. Add `--score` to reuse a checkpoint,
keeping the training architecture and solver flags. `--clean-moments`
refreshes normalization buffers on 4,096 training images before scoring.

## Single blocks and synthetic controls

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
six-pass schedule is available with `--passes 6 --cg_steps 2`. Saved BENDER configurations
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
Run `./run.sh baselines/test_residual.py` for focused checks.

## Other nonlinearities

The bend `x + V phi(N x - c)` has inverse `x - V phi(N x - c)` whenever
`N V = 0`. The [general shear](blocks/bends.py) accepts a callable.
`./run.sh run.py --phi tanh` and `--phi softplus` exercise two additional
differentiable profiles. The experiments use ReLU.

## Token BENDER

The token and vision autoencoder references now use ReLU. For the
original GELU training recipes add `--legacy-gelu` when training a
reference. Vision scoring recognizes earlier untagged GELU checkpoints.

[Token BENDER](token_bender.py) models a shared latent as a grid of
token coordinates. A patch can borrow information from a source patch
whose conditional log probability is a positional bias plus a scaled
query–key inner product, up to normalization. Its expected value vector
is a softmax-weighted sum. Attention reads only the unchanged coordinates
and the resulting shift lies in their orthogonal complement. This makes
the complete bend exactly invertible even if the attention map itself
loses information. See [the numerical checks](test_token_bender.py).
Run `./run.sh token_experiment.py mnist token --out outputs/mnist-token`.
Use `ae` in place of `token` for the transformer autoencoder, or
`cifar100` and `tiny` for the color datasets. These 20-epoch pilot runs use
validation data. The Tiny ImageNet release goes under `tiny-imagenet-200/`.

## Vision autoencoder benchmarks

For a stronger reference, the [hierarchical transformer](baselines/vision.py)
uses overlapping convolutions, learned position embeddings and two
self-attention stages at 8×8 and 4×4 in each direction. It is a hybrid.
The [convolutional reference](baselines/comparison.py) uses residual blocks.
Both store 224 pooled and 32 spatial values. L1 trains the reconstruction,
a temporary head learns to match paired views using all 256 coordinates,
and an image discriminator supplies an adversarial loss on reconstructions.
Neither auxiliary head is needed at evaluation. Use `--pooled-only` for
the earlier 224-coordinate input. The original `--legacy-gelu` recipe
includes that setting. The compact models and small token pilot instead
apply a direct whitened contrastive term to the full code.

The design draws on [early convolutions](https://arxiv.org/abs/2106.14881),
[multiscale transformer generation](https://arxiv.org/abs/2102.07074),
[Pixio](https://arxiv.org/abs/2512.15715) and
[WithinVAE](https://arxiv.org/abs/2610.36593).
These experiments compare systems with a common bottleneck. They do
not isolate the effect of replacing convolutions with attention.

```bash
./run.sh vision_experiment.py cifar100 vit --out outputs/cifar-vit
./run.sh vision_experiment.py cifar100 vit --out outputs/cifar-vit --score --test
```

Use `cnn` instead of `vit` for the convolutional reference. Substitute
`tiny` for `cifar100` to train at 64×64 for 50 epochs. The Tiny ImageNet
loader expects the original `train/`, `val/` and `wnids.txt` under
`$BENDER_DATA/tiny-imagenet-200/`. It reserves part of the training data
for model selection and uses the official validation set as the final test.
Omit `--test` for the internal validation split. The PNG shows ten inputs,
their reconstructions and sixty unconditional draws. Sample FID uses all
draws, with a separate flow fitted to the frozen codes.

### Optional decoder refinement

Freeze the Tiny ImageNet hybrid encoder, cache the codes of training images
and their reflections, and train only the decoder with a new critic for ten
epochs. Use the same frozen codes for evaluation. This is a separate
experiment from the common training recipe.

```bash
./run.sh refine_vision.py outputs/tiny-vit.pt --out outputs/tiny-refined
./run.sh vision_experiment.py tiny vit --score --test --out outputs/tiny-refined
```

Adding `--alex` to the first command uses cosine distances between
corresponding features from five convolutional layers of an ImageNet-trained
AlexNet. Torchvision downloads its standard weights if needed. This option
introduces external supervision into decoder fitting. Use a distinct output
stem and report it separately from the models trained from scratch.

## Files

| File | Content |
|---|---|
| `experiment.py`, `evaluate.py` | Four-block training and evaluation |
| `blocks/stack.py` | Forward fit with an intermediate sensitivity prior |
| `bender.py` | The network: blocks and a density of the sheet coordinates, all hyperparameters (`Config`), modes of operation (encode, decode, generate, denoise, fill in, cluster, anomalies) |
| `blocks/block.py` | The method, once for both kinds of block: sheet, encoder, regressions, fit |
| `blocks/maps.py` | How weights act on images: `Dense` (one location) and `Conv` (patches, weights shared over locations) |
| `densities/` | Densities of the sheet coordinates, each with sampling and, if it can guide the encoder, its score: mixture of Gaussians, autoregressive mixture for feature maps |
| `baselines/gradient.py` | The same network (a `BENDER`, one block or several) trained end to end by backpropagation through its forward and generative path; also stacked blocks as encoder |
| `baselines/autoencoder.py` | An ordinary convolutional autoencoder with a code of the same size |
| `baselines/pca.py` | PCA |
| `run.py` | Fit a network to MNIST or CIFAR-100 and compare it with PCA |
| `controls.py` | Controls with known truth: the assumed generative process as a network with known folds (its generative path makes the data), and data without folds |
| `data.py` | Data sets, and Gaussian points with the same covariance |

## Citation

```bibtex
@misc{wiest2026bender,
  title = {{BENDER}: Autoencoders from Bent Sheets},
  author = {Wiest, Davide},
  year = {2026},
  url = {https://axym.org/work/bender/}
}
```
