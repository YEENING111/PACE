"""Replay selected XY trajectories with NAVSIM v1.1 pdm_score."""

import argparse
import csv
import hashlib
import lzma
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np


NAVTEST_SIZE = 12146
NAVTEST_DIGEST = "8d42fef68542f095d0e03894fdaf38babfdc89f3fd7cdc26080c3a6009cb4108"


def load_predictions(path, allow_subset=False):
    with np.load(path, allow_pickle=False) as archive:
        tokens, xy = archive["tokens"], archive["xy"]
    if tokens.ndim != 1 or tokens.dtype.kind not in "SU" or not len(tokens):
        raise ValueError("Expected a nonempty string vector of scene tokens")
    tokens = tokens.astype(str).tolist()
    if len(set(tokens)) != len(tokens) or any(not token for token in tokens):
        raise ValueError("Duplicate or empty scene token")
    digest = hashlib.sha256("\n".join(sorted(tokens)).encode("ascii")).hexdigest()
    if not allow_subset and (len(tokens) != NAVTEST_SIZE or digest != NAVTEST_DIGEST):
        raise ValueError("Expected the complete 12,146-scene NavTest token set")
    if xy.shape != (len(tokens), 8, 2) or xy.dtype != np.float32 or not np.isfinite(xy).all():
        raise ValueError("Expected finite float32 XY predictions shaped [N, 8, 2]")
    return tokens, xy


def cache_paths(source, tokens):
    """Match each prediction to its metric cache path in prediction order."""
    if source.is_dir():
        index = {}
        for path in source.rglob("metric_cache.pkl"):
            token = path.parent.name
            if token in index:
                raise ValueError(f"Duplicate metric cache for {token}")
            index[token] = path
    else:
        with source.open("rb") as stream:
            mapping = pickle.load(stream)
        index = {key: source.parent / path for key, path in mapping.items()}
    result = []
    for token in tokens:
        path = index.get(token)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing metric cache for {token}")
        if path.parent.name != token or path.name != "metric_cache.pkl":
            raise ValueError(f"Incorrect cache path for {token}: {path}")
        result.append(path)
    return result


def central_poses(xy):
    """Estimate headings at 0.5 s intervals by central differences and extrapolate the last step."""
    points = np.zeros((9, 2), dtype=np.float64)
    points[1:] = xy
    dx, dy = (points[2:] - points[:-2]).T
    heading = np.arctan2(dy, dx)
    last = heading[-1] + (heading[-1] - heading[-2])
    return np.column_stack((xy, np.append(heading, last)))


def pdms100(subs):
    """Aggregate NAVSIM v1 submetrics into PDMS x 100."""
    nc, dac, ep, ttc, com = np.asarray(subs, dtype=np.float32).T
    return 100 * (nc * dac * (5 * ep + 5 * ttc + 2 * com) / 12).astype(np.float64)


@lru_cache(maxsize=1)
def _backend():
    """Import NAVSIM v1.1 scoring lazily."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer, PDMScorerConfig,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
        WeightedMetricIndex as W,
    )

    config = PDMScorerConfig()
    weights = (config.progress_weight, config.ttc_weight,
               config.comfortable_weight, config.driving_direction_weight)
    if weights != (5, 5, 2, 0) or not hasattr(W, "COMFORTABLE"):
        raise RuntimeError("Expected the NAVSIM v1 scoring configuration")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling, config)

    def replay(cache, xy):
        result = pdm_score(cache, Trajectory(central_poses(xy)), sampling, simulator, scorer)
        return np.array([result.no_at_fault_collisions, result.drivable_area_compliance,
                         result.ego_progress, result.time_to_collision_within_bound,
                         result.comfort, result.score], dtype=np.float64)

    return replay


def _score(job):
    path, xy = job
    try:
        replay = _backend()
        with lzma.open(path, "rb") as stream:
            subs = replay(pickle.load(stream), xy)
        if not np.isfinite(subs).all() or subs.min() < 0 or subs.max() > 1:
            raise ValueError(f"Invalid submetrics {subs}")
        return subs
    except Exception as exc:
        raise RuntimeError(f"Simulation failed for {path.parent.name}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metric-index", type=Path, required=True,
                        help="Metric cache root or token-to-path pickle")
    parser.add_argument("--navsim-root", type=Path, help="Checkout containing the navsim package")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-subset", action="store_true", help="Allow a scene subset")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.navsim_root is not None:
        root = args.navsim_root.resolve()
        if not (root / "navsim").is_dir():
            parser.error("--navsim-root must contain the navsim directory")
        sys.path.insert(0, str(root))
    tokens, xy = load_predictions(args.predictions, args.allow_subset)
    paths = cache_paths(args.metric_index, tokens)
    pdm_score = import_module("navsim.evaluate.pdm_score")
    if args.navsim_root is not None and not Path(pdm_score.__file__).resolve().is_relative_to(root):
        raise RuntimeError("NAVSIM was imported from outside the requested checkout")
    _backend()
    scope = "Subset" if args.allow_subset else "NavTest"
    print(f"{scope} | scenes={len(tokens)}", flush=True)
    jobs = zip(paths, xy)
    if args.workers == 1:
        subs = np.stack(list(map(_score, jobs)))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            subs = np.stack(list(pool.map(_score, jobs, chunksize=8)))
    scores = 100 * subs[:, -1]
    subs = subs[:, :5]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["token", "NC", "DAC", "EP", "TTC", "COM", "pdms100"])
        for token, row, score in zip(tokens, subs, scores):
            writer.writerow([token, *row.tolist(), float(score)])
    print(f"{scope} | PDMS x 100 = {scores.mean():.12f} | zeroes = {(scores == 0).sum()}")


if __name__ == "__main__":
    main()
