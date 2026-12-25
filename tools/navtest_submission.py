"""Build a regular NAVSIM v1.1 submission, or validate a trusted local one.

Run from the PACE checkout with the NAVSIM v1.1 and nuPlan v1.2 source
directories on PYTHONPATH. No model or GPU packages are needed here.
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
import navsim
from navsim.common.dataclasses import Trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vjepa_navsim.evaluate import central_poses, load_predictions

FIELDS = ("team_name", "authors", "email", "institution", "country / region")
SPLIT = "planning/script/config/common/train_test_split/scene_filter/navtest.yaml"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def official_tokens():
    file = Path(navsim.__file__).resolve().parent / SPLIT
    tokens = yaml.safe_load(file.read_text())["tokens"]
    check(len(tokens) == len(set(tokens)) == 12146, "Wrong official NavTest split")
    return set(tokens)


def validate(path, tokens, xy, required, expected=None):
    raw = path.read_bytes()
    check(b"numpy._core" not in raw, "NumPy 2 pickle references are incompatible with NumPy 1.23")
    with path.open("rb") as f:
        data = pickle.load(f)
        check(not f.read(1), "Trailing submission bytes")
    check(type(data) is dict and set(data) == {*FIELDS, "predictions"}, "Invalid submission keys")
    for k in FIELDS:
        check(type(data[k]) is str and data[k].strip(), "Empty metadata field " + k)
        if expected:
            check(data[k] == expected[k], "Metadata mismatch in " + k)
    runs = data["predictions"]
    check(type(runs) is list and len(runs) == 1, "Expected one trained policy")
    preds = runs[0]
    check(type(preds) is dict and set(preds) == required == set(tokens), "Token set mismatch")
    check(all(type(t) is str for t in preds), "Non-string token")
    digest = hashlib.sha256()
    for t, points in zip(tokens, xy):
        trajectory = preds[t]
        check(type(trajectory) is Trajectory, "Unexpected class for " + t)
        s = trajectory.trajectory_sampling
        check((s.num_poses, s.interval_length, s.time_horizon) == (8, 0.5, 4.0), "Wrong sampling for " + t)
        poses = trajectory.poses
        check(poses.shape == (8, 3) and np.isfinite(poses).all(), "Invalid poses for " + t)
        expected_poses = central_poses(points)
        check(np.array_equal(poses[:, :2], points), "Wrong XY for " + t)
        check(np.allclose(poses[:, 2], expected_poses[:, 2], rtol=0, atol=1e-13), "Wrong heading for " + t)
        digest.update(poses.astype("<f8").tobytes())
    return dict(n_scenes=len(preds), policies=len(runs), pose_shape=[8, 3], dt=0.5,
                horizon=4, poses_sha256=digest.hexdigest(), file_sha256=hashlib.sha256(raw).hexdigest(),
                file_bytes=len(raw), numpy=np.__version__, python=sys.version.split()[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Destination file, conventionally submission.pkl")
    p.add_argument("--check-only", action="store_true", help="Read only a trusted, existing submission")
    for name in ("team-name", "authors", "email", "institution", "country"):
        p.add_argument("--" + name)
    args = p.parse_args()
    values = [args.team_name, args.authors, args.email, args.institution, args.country]
    if not args.check_only or any(x is not None for x in values):
        if any(not x or not x.strip() for x in values):
            p.error("Provide all five metadata fields")
        meta = dict(zip(FIELDS, values))
    else:
        meta = None
    tokens, xy = load_predictions(args.predictions)
    required = official_tokens()
    check(set(tokens) == required, "The input differs from the official v1.1 token list")
    path = args.output
    if not args.check_only:
        if int(np.__version__.split(".")[0]) != 1:
            p.error("Use the official NumPy 1.23.4 environment for writing the pickle")
        if path.exists():
            p.error("Output exists. Use --check-only or choose a new output path")
        path.parent.mkdir(parents=True, exist_ok=True)
        predictions = {t: Trajectory(poses=central_poses(row)) for t, row in zip(tokens, xy)}
        tmp = path.with_suffix(".partial.pkl")
        with tmp.open("xb") as f:
            pickle.dump(dict(meta, predictions=[predictions]), f, protocol=4)
        validate(tmp, tokens, xy, required, meta)
        tmp.replace(path)
    print(json.dumps(validate(path, tokens, xy, required, meta), indent=2))


if __name__ == "__main__":
    main()
