"""Model selection uses the same runners for matched experiments."""

import unittest
from contextlib import redirect_stderr
from io import StringIO

from baselines import autoencoder, pca
from experiments import cli, tokens, vision


class Commands(unittest.TestCase):
    def test_select_baseline(self):
        for name, runner, extra in [
            ("cnn", vision, ["--out", "cnn"]),
            ("vit", vision, ["--out", "vit"]),
            ("token", tokens, ["--out", "small"]),
            ("plain", autoencoder, []),
            ("pca", pca, ["--out", "pca.json"]),
        ]:
            with self.subTest(name=name):
                args = [name, "cifar100", *extra]
                a = cli.parser().parse_args(["baseline", *args])
                b = cli.parser(baselines_only=True).parse_args(args)
                self.assertIs(a._run, runner.run)
                self.assertIs(b._run, runner.run)
                self.assertTrue(a.baseline and b.baseline)
                if runner is vision:
                    self.assertEqual(a.arch, name)
                    self.assertFalse(a.solver)
                if runner is tokens:
                    self.assertEqual(a.model, "ae")

    def test_vision_protocol(self):
        for data, epochs, steps in [("cifar100", 30, 5000), ("tiny", 50, 20000)]:
            for path, conditioned in [(["baseline", "vit"], False), (["vision"], True)]:
                with self.subTest(data=data, path=path):
                    args = cli.parser().parse_args([*path, data, "--out", "example"])
                    vision.resolve_options(args, args._parser)
                    self.assertEqual((args.epochs, args.updates), (epochs, steps))
                    self.assertEqual(args.condition_only, conditioned)
                    self.assertFalse(
                        args.pooled_only or args.solver or args.legacy_gelu
                    )

    def test_invalid_scoring_modes(self):
        for flags in [["--test"], ["--score", "--train-only"], ["--arch", "cnn"]]:
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                cli.main(["vision", "--out", "example", *flags])
            self.assertEqual(exc.exception.code, 2)
