"""Verify the selected inference files against the installed package manifest."""
import argparse
import hashlib
import json
from pathlib import Path


VAE = "vae_decoder.safetensors"
FILES = {
    "v1": ("pace.safetensors", VAE),
    "dino": ("pace_dino.safetensors", VAE),
    "v2": ("front_v2.safetensors", "decoder_v2.safetensors", VAE),
}


def manifest():
    return json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))


def verify_file(root, filename):
    expected = manifest()[filename]
    path = Path(root) / filename
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("planner", choices=[*FILES, "all"], help="v1 means V-JEPA. Use dino for DINOv2.")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    args = p.parse_args()
    names = manifest() if args.planner == "all" else FILES[args.planner]
    for name in names:
        try:
            print("OK", verify_file(args.weights, name))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
