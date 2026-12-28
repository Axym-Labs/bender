"""Model selectors for the comparison experiments."""

from baselines import autoencoder, pca
from experiments import tokens, vision


def register(parser):
    models = parser.add_subparsers(title="baselines", required=True)
    for name, description, runner, options in [
        ("vit", "Hierarchical transformer autoencoder", vision, {"arch": "vit"}),
        ("cnn", "Residual convolutional autoencoder", vision, {"arch": "cnn"}),
        ("token", "Small nonoverlapping patch autoencoder", tokens, {"kind": "ae"}),
        ("plain", "Convolutional reconstruction only", autoencoder, {}),
        ("pca", "PCA and untrained feature controls", pca, {}),
    ]:
        p = models.add_parser(name, help=description, description=description)
        runner.configure(p, **options)
        p.set_defaults(_run=runner.run, _parser=p, baseline=True)
