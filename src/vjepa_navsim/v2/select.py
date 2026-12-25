"""Select with causal EC in timestamp order within each continuous log segment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from .batches import batches
from .sequence import CausalSelector, chord25


def groups(tokens, log, time_us):
    if len(np.unique(tokens)) != len(tokens) or len(tokens) != len(log) or len(log) != len(time_us):
        raise ValueError("Inconsistent metadata")
    order = np.lexsort((time_us, log))
    gap = np.diff(time_us[order])
    same = log[order][1:] == log[order][:-1]
    if np.any(same & (gap <= 0)):
        raise ValueError("Duplicate timestamp within a log")
    cuts = np.flatnonzero(~same | (gap > 550000)) + 1
    return np.split(order, cuts)


def load_candidates(folder, tokens):
    n = len(tokens)
    xy = np.empty((n, 256, 8, 2), np.float32)
    logits = np.empty((n, 256, 8), np.float32)
    utility = np.empty((n, 256), np.float32)
    for j, ids, seed in batches(n):
        with np.load(folder / f"{j:04d}.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(tokens[ids], a["tokens"])
            np.testing.assert_array_equal(ids, a["ids"])
            if int(a["seed"]) != seed:
                raise ValueError("Seed mismatch")
            for key, arr in (("xy", xy), ("logits", logits), ("utility", utility)):
                x = a[key]
                if x.shape != (len(ids), *arr.shape[1:]) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid {key} at batch {j}")
                arr[ids] = x
    return xy, logits, utility


def select_segment(task):
    ids, logs, times, ego, xy, logits, utility = task
    selector = CausalSelector()
    chosen = []
    for j, row in enumerate(ids):
        pick, ok = selector.select(logs[j], times[j], ego[j, 4:8], xy[j], logits[j], utility[j])
        chosen.append((row, pick, -1 if ok is None else int(ok[pick])))
    return chosen


def select(data, arrays, *, workers=1):
    tokens, logs, times, ego = (data[k] for k in ("tokens", "log", "time_us", "ego"))
    if ego.shape != (len(tokens), 20) or not np.isfinite(ego).all():
        raise ValueError("Expected 20 finite ego features for each scene")
    segments = groups(tokens, logs, times)
    xy, logits, utility = arrays
    if not len(tokens) or workers < 1:
        raise ValueError("Missing scenes or invalid worker count")
    idx = np.full(len(tokens), -1, np.int32)
    ec = np.full(len(tokens), -1, np.int8)
    # Limit copies of the candidate tensors held by pending tasks.
    def segment(ids):
        return ids, logs[ids], times[ids], ego[ids], xy[ids], logits[ids], utility[ids]
    gather = sorted(segments, key=len, reverse=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(gather), 8*workers):
            jobs = (segment(ids) for ids in gather[start:start+8*workers])
            for rows in pool.map(select_segment, jobs):
                for i, k, passed in rows:
                    idx[i], ec[i] = k, passed
            if start % (workers*32) == 0:
                print("Selected", int((idx >= 0).sum()), "/", len(tokens), flush=True)
    if (idx < 0).any():
        raise RuntimeError("Incomplete selection")
    selected = xy[np.arange(len(idx)), idx]
    poses = np.dstack((selected, chord25(selected)))
    return dict(tokens=tokens, index=idx, ec=ec, poses=poses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--navsim-root", type=Path, help="Checkout containing the v2 navsim package")
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--proposals", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", "--out", dest="out", type=Path, required=True)
    args = p.parse_args()
    if args.navsim_root:
        sys.path.insert(0, str(args.navsim_root.resolve()))
    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.metadata, allow_pickle=False) as src:
        data = {k: src[k] for k in ("tokens", "log", "time_us", "ego")}
    arrays = load_candidates(args.proposals, data["tokens"])
    pred = select(data, arrays, workers=args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **pred)
    print("Selected", len(pred["tokens"]), "scenes", int((pred["ec"] >= 0).sum()), "pairs")


if __name__ == "__main__":
    main()
