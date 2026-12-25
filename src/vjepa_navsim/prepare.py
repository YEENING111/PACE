"""Pack ego states and relative image paths. Only open trusted NAVSIM logs or records."""
import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from .evaluate import NAVTEST_DIGEST

CAMERAS = ("cam_f0", "cam_l0", "cam_r0", "cam_b0")


def frame_paths(history):
    if len(history) != 4:
        raise ValueError("Expected four historical frames ending at the current time")
    cameras = [{k.lower(): v["data_path"] for k, v in frame["cams"].items()} for frame in history]
    result = [str(frame[cam]) for cam in CAMERAS for frame in cameras]
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in result):
        raise ValueError("Expected paths relative to the sensor blob directory")
    return result


def state_vector(statuses):
    if len(statuses) != 4:
        raise ValueError("Expected four ego poses in the current rear-axle frame")
    now = statuses[-1]
    parts = [now.driving_command, now.ego_velocity, now.ego_acceleration]
    parts.extend(s.ego_pose for s in statuses)
    return np.concatenate(parts).astype(np.float32)


def from_logs(directory, wanted):
    from navsim.common.dataclasses import AgentInput, SensorConfig

    sensors = SensorConfig.build_no_sensors()
    seen = set()
    for path in sorted(directory.glob("*.pkl")):
        with path.open("rb") as f:
            frames = pickle.load(f)
        for i, current in enumerate(frames):
            token = current["token"]
            if token not in wanted:
                continue
            if i < 3 or token in seen:
                raise ValueError(f"Duplicate scene or incomplete history for {token}")
            history = frames[i - 3:i + 1]
            agent = AgentInput.from_scene_dict_list(
                scene_dict_list=history, sensor_blobs_path=Path("."),
                num_history_frames=4, sensor_config=sensors,
            )
            yield token, state_vector(agent.ego_statuses), frame_paths(history)
            seen.add(token)
    if seen != wanted:
        raise ValueError(f"Missing {len(wanted - seen)} requested scenes in logs")


def from_records(records):
    import torch

    for path in sorted(records.glob("*_meta.pt")):
        record = torch.load(path, map_location="cpu", weights_only=True)
        ego = record["ego_current_state"].float().numpy()
        yield path.name.removesuffix("_meta.pt"), ego, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--logs", type=Path, help="Trusted NAVSIM log .pkl directory")
    inputs.add_argument("--records", type=Path, help="Existing <token>_meta.pt directory for flat JPEG files")
    index = p.add_mutually_exclusive_group()
    index.add_argument("--tokens", type=Path, help="One scene token per line")
    index.add_argument("--metric-dir", type=Path, help="Read only directory names to identify scenes")
    p.add_argument("--navsim-root", type=Path, help="Checkout containing navsim/")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--flat-images", action="store_true", help="Use flat token-based JPEG files")
    p.add_argument("--allow-subset", action="store_true", help="Allow a token subset")
    args = p.parse_args()
    if args.logs:
        if args.navsim_root:
            sys.path.insert(0, str(args.navsim_root.resolve()))
        if args.tokens:
            names = args.tokens.read_text().split()
        elif args.metric_dir:
            names = [file.parent.name for file in args.metric_dir.rglob("metric_cache.pkl")]
        else:
            p.error("Supply --tokens or --metric-dir with --logs")
        if not names or len(set(names)) != len(names):
            p.error("Expected a nonempty list of unique tokens")
        rows = sorted(from_logs(args.logs, set(names)), key=lambda row: row[0])
    else:
        if args.tokens or args.metric_dir:
            p.error("--records uses the token names of all records")
        rows = list(from_records(args.records))
    if not rows:
        p.error("No records found")
    tokens, ego, paths = zip(*rows)
    digest = hashlib.sha256("\n".join(tokens).encode("ascii")).hexdigest()
    if not args.allow_subset and digest != NAVTEST_DIGEST:
        p.error("Token set does not match the 12,146-scene NavTest split")
    ego = np.stack(ego)
    if ego.shape != (len(tokens), 20) or not np.isfinite(ego).all():
        p.error("Invalid ego state array")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(tokens=np.asarray(tokens), ego=ego)
    if args.logs and not args.flat_images:
        data["paths"] = np.asarray(paths)
    with args.output.open("wb") as f:
        np.savez_compressed(f, **data)
    print(f"Saved {len(tokens)} scenes. Ego SHA-256 {hashlib.sha256(ego.tobytes()).hexdigest()}")


if __name__ == "__main__":
    main()
