"""Unified CLI entry point for PACE training, inference and evaluation."""
import argparse
from importlib import import_module
import sys

from . import __version__


COMMANDS = {
    "train": {
        "stage0": ("train.stage0", "main", "Train displacement VAE and build 13-class reference index"),
        "stage1": ("train.stage1", "main", "Run certified positive exploration and build rollout pool"),
        "stage2": ("train.stage2", "main", "Train visual encoder and factorized trajectory scorer"),
        "stage3": ("train.stage3", "main", "Align one-step latent proposal decoder on frozen features"),
    },
    "v1": {
        "prepare": ("prepare", "main", "Prepare V-JEPA observations"),
        "infer": ("infer", "main", "Predict V-JEPA trajectories in one pass"),
        "dino-prepare": ("dino_prepare", "main", "Prepare DINOv2 observations and calibration"),
        "dino-infer": ("dino_infer", "main", "Predict DINOv2 trajectories in one pass"),
        "merge": ("infer", "merge", "Merge prediction shards from one planner"),
        "verify": ("verify", "main", "Compare v1 predictions or scores to reference hashes"),
        "evaluate": ("evaluate", "main", "Replay predictions with NAVSIM v1.1 pdm_score"),
    },
    "v2": {
        "prepare": ("v2.prepare", "main", "Prepare observations and stream timing"),
        "infer": ("v2.infer", "main", "Generate 256 V-JEPA candidates per scene"),
        "select": ("v2.select", "main", "Select trajectories in timestamp order with causal EC"),
        "verify": ("v2.verify", "main", "Compare predictions to the causal EC NavTest reference"),
        "evaluate": ("v2.evaluate", "main", "Compute corrected v2 EPDMS with evaluation EC"),
        "check": ("v2.model", "main", "Load the three v2 components and run a CPU check"),
    },
}


def main():
    parser = argparse.ArgumentParser(prog="pace", description=__doc__)
    parser.add_argument("--version", action="version", version=f"PACE {__version__}")
    stages = parser.add_subparsers(dest="version", required=True)
    for version, actions in COMMANDS.items():
        help_text = "PACE staged training" if version == "train" else f"NAVSIM {version}"
        group = stages.add_parser(version, help=help_text)
        commands = group.add_subparsers(dest="action", required=True)
        for action, (module, function, label) in actions.items():
            cmd = commands.add_parser(action, help=label, add_help=False)
            cmd.set_defaults(target=(module, function))
    stages.add_parser("weights", help="Verify inference file checksums", add_help=False)
    end = 2 if sys.argv[1:2] == ["weights"] else 3
    args = parser.parse_args(sys.argv[1:end])
    module, function = ("weights", "main") if args.version == "weights" else args.target
    entry = getattr(import_module("." + module, __package__), function)
    original = sys.argv
    try:
        sys.argv = [" ".join(["pace", *original[1:end]]), *original[end:]]
        return entry()
    finally:
        sys.argv = original
