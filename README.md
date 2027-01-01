# BENDER

**Autoencoders derived from a generative model of bent sheets**

[Research update](https://axym.org/work/bender/) · [Python API](bender.py) · [Training options](training/README.md)

BENDER maps a low-dimensional distribution into image space through a sequence of
embeddings and bends. The encoder estimates the coordinates that generated an
observation. The original model preserves a set of linear readings and projects
onto each sheet. The feedforward experiments learn to estimate the coordinates
directly, allowing several positions to generate the same image.

## Setup

Use Python 3.11 or later. Image experiments use CUDA. The unit tests also run on CPU.
The `vision` extra supplies image loading and Inception FID dependencies.

```bash
uv sync --extra vision
./run.sh -m unittest discover
./run.sh --help
./run.sh baseline --help
```

Set `BENDER_DATA` to the directory containing the datasets. It defaults to
`~/main/data`. Use the original uncompressed releases and trusted checkpoints.

| Dataset argument | Files under `BENDER_DATA` |
|---|---|
| `cifar100` | `cifar-100/cifar-100-python/{train,test}` |
| `mnist` | Four IDX files in `MNIST/raw/` |
| `tiny` | `tiny-imagenet-200/{train/,val/,wnids.txt}` |

## Vision models

To train and score the conditional transformer and two reference autoencoders on
the same CIFAR-100 split, give each run its own output stem.

```bash
./run.sh vision cifar100 --out outputs/bender
./run.sh baseline vit cifar100 --out outputs/vit
./run.sh baseline cnn cifar100 --out outputs/cnn
```

All three use the [same training and evaluation code](experiments/vision.py).
The transformers have overlapping convolutional embeddings and attention at
8×8 and 4×4. In BENDER, attention conditions the residual response. In the
transformer AE, attention adds its own residual. The CNN uses residual
convolutions. All encode 224 pooled and 32 spatial coordinates. Training
combines L1 reconstruction, contrastive learning on all 256 coordinates
through a temporary head, and an image discriminator on reconstructions.

| Dataset | Training epochs | Flow updates | Final evaluation split |
|---|---:|---:|---|
| `cifar100` | 30 | 5,000 | Official test |
| `tiny` | 50 | 20,000 | Official validation |

Training saves a `.pt` checkpoint and scores on internal validation data.
The JSON contains scores and the PNG shows inputs, reconstructions and draws.
Use `--train-only` to defer scoring. Reuse an existing checkpoint with
`--score`. Add `--test` for final evaluation.

```bash
./run.sh vision cifar100 --out outputs/bender --score
./run.sh baseline vit cifar100 --out outputs/vit --score --test
```

Use `--epochs` and `--updates` to set the budget. The earlier long CIFAR-100
AE recipe used `--legacy-gelu --epochs 100 --updates 20000`. This also
selects the earlier pooled-only head. Use `--pooled-only` to isolate the
head change with ReLU. Scoring restores the activation from the checkpoint.
For the earlier decoder correction use `vision --solver` and keep that flag
when scoring. Add `--arch vit` or `--arch cnn` for direct-attention or CNN
correction controls.

The design draws on [early convolutions](https://arxiv.org/abs/2106.14881),
[multiscale transformer generation](https://arxiv.org/abs/2102.07074),
[Pixio](https://arxiv.org/abs/2512.15715) and
[WithinVAE](https://arxiv.org/abs/2610.36593).

## Select a baseline

Use `./run.sh baseline MODEL --help` or `python -m baselines MODEL --help`
in the project environment. For example, `./run.sh baseline pca cifar100 --out outputs/pca.json`
scores the PCA and untrained stack controls.

| Model | Implementation | Datasets |
|---|---|---|
| `vit` | [Hierarchical transformer AE](baselines/vit.py) | CIFAR-100, Tiny ImageNet |
| `cnn` | [Residual convolutional AE](baselines/cnn.py) | CIFAR-100, Tiny ImageNet |
| `token` | [Small transformer AE](baselines/token.py) | All three |
| `plain` | [Convolutional AE trained on reconstruction alone](baselines/autoencoder.py) | MNIST, CIFAR-100 |
| `pca` | [PCA and untrained stacks](baselines/pca.py) | MNIST, CIFAR-100 |

The small [token model](blocks/token.py) uses nonoverlapping patches and
invertible conditional bends. Run `./run.sh token mnist --out outputs/token`
and `./run.sh baseline token mnist --out outputs/token-ae` for the paired pilot.

## Four-block BENDER

The [stack](experiments/stack.py) has three convolutional blocks and a dense
block with a nonlinear branch. The code has 256 coordinates. MNIST is padded
to 32×32. Use `forward` for local construction, `paired` to include a local
paired-view prior or `gradient` to train end to end.

```bash
for dataset in mnist cifar100; do
    for fit in forward gradient; do
        stem="outputs/$dataset-$fit"
        ./run.sh stack "$dataset" "$fit" --out "$stem"
        ./run.sh score "$dataset" "$stem.pt" --test --out "$stem-test"
    done
done
```

By default the gradient fit uses squared error, whitened paired views at
weight 0.02 and [two geometric priors](training/README.md). Add `--wide`
to both commands for the larger gradient model. For the compact feedforward
variant, use the following commands. Add `--tied` to share displacement weights
or `--bf16` for mixed precision.

```bash
./run.sh stack cifar100 gradient --free --epochs 10 --out outputs/free
./run.sh score cifar100 outputs/free.pt --updates 5000 --out outputs/free-val
```

## Evaluation and diagnostics

The [shared metrics](experiments/metrics.py) include cosine 8-NN after
training-set whitening and squared pixel error relative to centered pixel
variation. Sampling fits a density on frozen codes. Color image FID uses
2,048 Inception features from `pytorch-fid`, which downloads weights on first
use. MNIST distances use a digit classifier trained only for evaluation
and have different units. Stack scoring also evaluates a Gaussian mixture on
MNIST. Set `--updates 0` on `score` to skip the flow.

```bash
./run.sh single --phi tanh
./run.sh gradient --data cifar100 --block conv --latent 4 --folds 500 --epochs 90
./run.sh controls folded
./run.sh controls foldfree
```

For optional decoder refinement on a trained Tiny ImageNet transformer AE,
run `./run.sh refine outputs/tiny-vit.pt --out outputs/refined` and
`./run.sh baseline vit tiny --out outputs/refined --score --test`.
The optional `--alex` flag adds externally supervised AlexNet features
during refinement. Report those runs separately.

## Citation

```bibtex
@misc{wiest2026bender,
  title = {{BENDER}: Autoencoders from Bent Sheets},
  author = {Wiest, Davide},
  year = {2026},
  note = {Axym Labs research update},
  url = {https://axym.org/work/bender/}
}
```
