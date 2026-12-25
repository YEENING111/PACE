"""Check causal EC predictions against the NavTest reference digests."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import numpy as np


def fingerprints(tokens, index, ec, poses):
    if len(tokens) != 12146 or len(set(tokens)) != 12146 or poses.shape != (12146, 8, 3):
        raise ValueError("Expected a complete NavTest prediction archive")
    if index.shape != (12146,) or ec.shape != index.shape or not np.isfinite(poses).all():
        raise ValueError("Malformed predictions")
    if index.dtype.kind not in "iu" or index.min() < 0 or index.max() >= 256:
        raise ValueError("Invalid index")
    if not np.isin(ec, [-1, 0, 1]).all():
        raise ValueError("Invalid EC")
    return {
        "tokens": sha256(("\n".join(tokens) + "\n").encode("ascii")).hexdigest(),
        "index": sha256(index.astype("<i4").tobytes()).hexdigest(),
        "selected_xy": sha256(poses[..., :2].astype("<f4").tobytes()).hexdigest(),
        "heading_rounded_1e-8": sha256(np.rint(poses[..., 2]*1e8).astype("<i8").tobytes()).hexdigest(),
        "ec_at_selection": sha256(ec.astype("i1").tobytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    args = p.parse_args()
    reference = json.loads(Path(__file__).with_name("reference.json").read_text())["causal"]
    with np.load(args.predictions, allow_pickle=False) as data:
        actual = fingerprints(*(data[k] for k in ("tokens", "index", "ec", "poses")))
    errors = [k for k, v in actual.items() if v != reference["sha256"][k]]
    if errors:
        raise SystemExit("Different from the reference: " + ", ".join(errors))
    print("All 12,146 predictions match the causal EC reference digests")


if __name__ == "__main__":
    main()
