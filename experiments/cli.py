"""The public command line for experiments and baselines."""

import argparse

from baselines.cli import register
from experiments import controls, gradient, refine, score, single, stack, tokens, vision


def parser(baselines_only=False):
    if baselines_only:
        p = argparse.ArgumentParser(prog="python -m baselines")
        register(p)
        return p
    p = argparse.ArgumentParser(
        prog="./run.sh", description="BENDER models, baselines and evaluation"
    )
    commands = p.add_subparsers(title="commands", required=True)
    register(commands.add_parser("baseline", help="Choose a reference model"))
    for name, description, runner in [
        ("vision", "Feedforward BENDER with conditional attention", vision),
        ("token", "Small token BENDER", tokens),
        ("stack", "Fit a convolutional and dense BENDER stack", stack),
        ("score", "Evaluate a stack checkpoint", score),
        ("single", "Construct one block and compare with PCA", single),
        ("gradient", "Train a configurable BENDER stack with Adam", gradient),
        ("controls", "Run synthetic controls", controls),
        ("refine", "Refine a frozen Tiny ImageNet transformer's decoder", refine),
    ]:
        child = commands.add_parser(name, help=description, description=description)
        runner.configure(child)
        child.set_defaults(_run=runner.run, _parser=child, baseline=False)
    return p


def main(argv=None, *, baselines_only=False):
    args = parser(baselines_only).parse_args(argv)
    run = vars(args).pop("_run")
    command = vars(args).pop("_parser")
    run(args, command)
