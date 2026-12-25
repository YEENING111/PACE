"""Prepare four-frame observations and timing from trusted NAVSIM logs."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np

from ..prepare import frame_paths, state_vector


def observations(root, tokens):
    from navsim.common.dataclasses import AgentInput, SensorConfig

    wanted = set(tokens)
    if not wanted or len(wanted) != len(tokens):
        raise ValueError("Specify unique scene tokens")
    rows = {}
    sensors = SensorConfig.build_no_sensors()
    for p in sorted(root.glob("*.pkl")):
        with p.open("rb") as f:
            frames = pickle.load(f)
        for i, frame in enumerate(frames):
            t = frame["token"]
            if t not in wanted:
                continue
            if i < 3 or t in rows:
                raise ValueError(f"Duplicate or incomplete history: {t}")
            hist = frames[i-3:i+1]
            inp = AgentInput.from_scene_dict_list(
                scene_dict_list=hist, sensor_blobs_path=Path("."), num_history_frames=4,
                sensor_config=sensors)
            rows[t] = (frame["log_name"], int(frame["timestamp"]),
                       state_vector(inp.ego_statuses), frame_paths(hist))
    if set(rows) != wanted:
        raise ValueError(f"Missing {len(wanted-set(rows))} requested scenes")
    ids = sorted(rows)
    log, timestamp, ego, paths = zip(*(rows[t] for t in ids))
    return dict(tokens=np.array(ids), log=np.array(log), time_us=np.array(timestamp, dtype=np.int64),
                ego=np.stack(ego), paths=np.asarray(paths))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--navsim-root", type=Path, help="Checkout containing the v2 navsim package")
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--output", "--out", dest="out", type=Path, required=True)
    a = p.parse_args()
    if a.navsim_root:
        sys.path.insert(0, str(a.navsim_root.resolve()))
    data = observations(a.logs, a.tokens.read_text().split())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as fp:
        np.savez_compressed(fp, **data)
    print(len(data['tokens']), "scenes from", len(set(data['log'])), "logs")


if __name__ == "__main__":
    main()
