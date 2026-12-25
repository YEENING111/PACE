"""Build DINO inputs from trusted NAVSIM v1 logs or pre-extracted inputs."""

import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from .evaluate import NAVTEST_DIGEST
from .prepare import CAMERAS, frame_paths, from_records, state_vector


def groups(n, batch_size=1):
    """Use whole scenes per rank. Batch size one reproduces the reference."""
    if n < 1 or batch_size < 1:
        raise ValueError("Expected positive scene count and batch size")
    return [np.arange(i, min(n, i + batch_size)) for i in range(0, n, batch_size)]


def calibration(frame):
    """Extract the current frame's K, sensor-to-lidar R and t, and distortion."""
    if not np.array_equal(frame["lidar2ego"], np.eye(4)):
        raise ValueError("Expected the NAVSIM v1 lidar frame to coincide with the ego frame")
    cameras = {k.lower(): v for k, v in frame["cams"].items()}
    fields = ("cam_intrinsic", "sensor2lidar_rotation", "sensor2lidar_translation", "distortion")
    result = []
    for name in CAMERAS:
        pieces = [np.ravel(cameras[name][field]) for field in fields]
        if [len(p) for p in pieces] != [9, 9, 3, 5]:
            raise ValueError(f"Invalid calibration for {name}")
        result.append(np.concatenate(pieces))
    result = np.asarray(result, dtype="<f8")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite camera calibration")
    return result


def from_logs(directory, wanted):
    from navsim.common.dataclasses import AgentInput, SensorConfig

    sensors = SensorConfig.build_no_sensors()
    rows, rigs = {}, {}
    for path in sorted(directory.glob("*.pkl")):
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        local = {}
        for i, current in enumerate(frames):
            token = current["token"]
            if token not in wanted:
                continue
            if i < 3 or token in rows:
                raise ValueError(f"Duplicate scene or incomplete history for {token}")
            history = frames[i - 3:i + 1]
            agent = AgentInput.from_scene_dict_list(
                scene_dict_list=history, sensor_blobs_path=Path("."),
                num_history_frames=4, sensor_config=sensors,
            )
            cal = calibration(current)
            # Ignore subnanometre roundoff only when matching rigs. Store full precision.
            key = hashlib.sha256(np.round(cal, 9).tobytes()).digest()
            local.setdefault(key, cal)
            rows[token] = state_vector(agent.ego_statuses), frame_paths(history), key
        rigs.update(local)
    if set(rows) != wanted:
        raise ValueError(f"Missing {len(wanted - set(rows))} requested scenes in logs")
    order = sorted(rigs)
    lookup = {key: i for i, key in enumerate(order)}
    tokens = sorted(rows)
    ego, paths, keys = zip(*(rows[token] for token in tokens))
    return dict(tokens=np.asarray(tokens), ego=np.stack(ego), paths=np.asarray(paths),
                rig=np.array([lookup[k] for k in keys], dtype=np.int64),
                cal=np.stack([rigs[k] for k in order]))


def from_extracted(records, calibration_path):
    """Join a token-indexed camera calibration archive to pre-extracted ego states."""
    if records.is_dir():
        rows = list(from_records(records))
        if not rows:
            raise ValueError("No ego state records found")
        data = dict(tokens=np.array([r[0] for r in rows]), ego=np.stack([r[1] for r in rows]))
    else:
        with np.load(records, allow_pickle=False) as z:
            data = dict(tokens=z["tokens"].astype(str), ego=z["ego"])
            if "paths" in z:
                data["paths"] = z["paths"].astype(str)
    with np.load(calibration_path, allow_pickle=False) as z:
        names = tuple(str(s).lower() for s in z["camera"].astype(str))
        if names != CAMERAS:
            raise ValueError("Expected camera order F0, L0, R0, B0")
        ids, rig = z["tokens"].astype(str), z["rig"]
        if ids.ndim != 1 or len(set(ids)) != len(ids) or ids.shape != rig.shape:
            raise ValueError("Expected one calibration index per unique token")
        lookup = {token: i for i, token in enumerate(ids)}
        if not set(data["tokens"]).issubset(lookup):
            raise ValueError("Missing camera calibration for one or more tokens")
        data["rig"] = rig[[lookup[t] for t in data["tokens"]]]
        data["cal"] = z["cal"]
    return data


def _validated(data):
    tokens = data["tokens"].astype(str)
    if tokens.ndim != 1 or not len(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("Expected a nonempty vector of unique scene tokens")
    if any(not t or any(c not in "0123456789abcdefABCDEF" for c in t) for t in tokens):
        raise ValueError("Expected hexadecimal scene tokens")
    ego, cal = data["ego"].astype(np.float32), data["cal"].astype(np.float64)
    rig = data["rig"]
    if ego.shape != (len(tokens), 20) or not np.isfinite(ego).all():
        raise ValueError("Expected 20 finite ego state values per scene")
    if cal.ndim != 3 or cal.shape[1:] != (4, 26) or not np.isfinite(cal).all():
        raise ValueError("Expected a finite calibration bank of shape [rigs, 4, 26]")
    if (rig.shape != tokens.shape or rig.dtype.kind not in "iu"
            or np.any(rig < 0) or np.any(rig >= len(cal))):
        raise ValueError("Invalid camera rig indices")
    order = np.argsort(tokens)
    paths = None
    if "paths" in data:
        paths = data["paths"].astype(str)
        if paths.shape != (len(tokens), 16):
            raise ValueError("Expected sixteen relative image paths per scene")
        if any(not p or Path(p).is_absolute() or ".." in Path(p).parts for p in paths.flat):
            raise ValueError("Image paths must be relative to the sensor blob directory")
        paths = paths[order]
    return tokens[order], ego[order], paths, rig[order].astype(np.int64), cal


def metadata(path):
    """Return sorted tokens, ego states, optional paths, rig indices and calibrations."""
    with np.load(path, allow_pickle=False) as data:
        return _validated(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--logs", type=Path, help="Trusted NAVSIM log .pkl directory")
    inputs.add_argument("--records", type=Path, help="Ego NPZ file or directory of <token>_meta.pt")
    p.add_argument("--calibration", type=Path, help="NPZ with tokens, rig, camera and cal for --records")
    index = p.add_mutually_exclusive_group()
    index.add_argument("--tokens", type=Path, help="One scene token per line")
    index.add_argument("--metric-dir", type=Path, help="Use only directory names to identify scenes")
    p.add_argument("--navsim-root", type=Path, help="Checkout containing navsim/")
    p.add_argument("--flat-images", action="store_true",
                   help="Use token-based JPEG filenames instead of relative paths from the logs")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-subset", action="store_true", help="Allow a token subset")
    args = p.parse_args()
    if args.logs:
        if args.calibration or not (args.tokens or args.metric_dir):
            p.error("With --logs supply --tokens or --metric-dir, and omit --calibration")
        if args.navsim_root:
            sys.path.insert(0, str(args.navsim_root.resolve()))
        names = (args.tokens.read_text().split() if args.tokens else
                 [path.parent.name for path in args.metric_dir.rglob("metric_cache.pkl")])
        if not names or len(names) != len(set(names)):
            p.error("Expected a nonempty list of unique tokens")
        inputs = from_logs(args.logs, set(names))
    else:
        if not args.calibration or args.tokens or args.metric_dir:
            p.error("With --records supply --calibration and omit --tokens and --metric-dir")
        inputs = from_extracted(args.records, args.calibration)
    tokens, ego, paths, rig, cal = _validated(inputs)
    if not args.allow_subset and hashlib.sha256("\n".join(tokens).encode("ascii")).hexdigest() != NAVTEST_DIGEST:
        p.error("Token set does not match the 12,146-scene NavTest split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(tokens=tokens, ego=ego, rig=rig, cal=cal)
    if paths is not None and not args.flat_images:
        data["paths"] = paths
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **data)
    print(f"Saved {len(tokens)} scenes and {len(cal)} camera rigs")
    print(f"Ego SHA-256 {hashlib.sha256(ego.tobytes()).hexdigest()}")


if __name__ == "__main__":
    main()
