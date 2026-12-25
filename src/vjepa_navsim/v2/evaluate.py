"""Replay one prediction per NavTest scene with the corrected NAVSIM v2 devkit.

Only tokens and relative poses enter replay. EC is computed from the simulated
trajectories and timestamps in the trusted v2 metric cache, independently of
any compatibility flags produced during inference.
"""

import argparse
import csv
import hashlib
import lzma
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..evaluate import NAVTEST_DIGEST, NAVTEST_SIZE, cache_paths


METRICS = {
    "NC": "no_at_fault_collisions",
    "DAC": "drivable_area_compliance",
    "DDC": "driving_direction_compliance",
    "TLC": "traffic_light_compliance",
    "EP": "ego_progress",
    "TTC": "time_to_collision_within_bound",
    "LK": "lane_keeping",
    "HC": "history_comfort",
}


def load_predictions(path, allow_subset=False):
    with np.load(path, allow_pickle=False) as data:
        tokens, poses = data["tokens"], data["poses"]
    if tokens.ndim != 1 or tokens.dtype.kind not in "SU" or not len(tokens):
        raise ValueError("Expected a nonempty string vector of scene tokens")
    tokens = tokens.astype(str).tolist()
    if len(set(tokens)) != len(tokens) or any(not token for token in tokens):
        raise ValueError("Duplicate or empty scene token")
    digest = hashlib.sha256("\n".join(sorted(tokens)).encode("ascii")).hexdigest()
    if not allow_subset and (len(tokens) != NAVTEST_SIZE or digest != NAVTEST_DIGEST):
        raise ValueError("Expected the complete 12,146-scene NavTest token set")
    if poses.shape != (len(tokens), 8, 3) or poses.dtype.kind != "f" or not np.isfinite(poses).all():
        raise ValueError("Expected finite floating-point poses [N, 8, 3] with headings in radians")
    return tokens, poses.astype(np.float64, copy=False)


@lru_cache(maxsize=1)
def _backend():
    from omegaconf import OmegaConf
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script import run_pdm_score_one_stage as official
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer, PDMScorerConfig,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

    yaml = Path(official.__file__).parent / "config/pdm_scoring/scorer/pdm_scorer.yaml"
    config = OmegaConf.load(yaml).config
    cfg = PDMScorerConfig(**{k: v for k, v in config.items() if not k.startswith("_")})
    weights = (cfg.progress_weight, cfg.ttc_weight, cfg.lane_keeping_weight,
               cfg.history_comfort_weight, cfg.two_frame_extended_comfort_weight)
    if weights != (5, 5, 2, 2, 2) or not cfg.human_penalty_filter or cfg.stopped_speed_threshold != 0.005:
        raise RuntimeError("Expected the NAVSIM v2 NavTest YAML with human penalty filtering enabled")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    waypoints = TrajectorySampling(num_poses=8, interval_length=0.5)

    def replay(cache, poses):
        if cache.scene_type != SceneFrameType.ORIGINAL:
            raise ValueError("NavTest requires original scenes")
        if cache.timepoint.time_us != cache.ego_state.time_point.time_us:
            raise ValueError("Inconsistent scene timestamp")
        frame, states = pdm_score(
            cache, Trajectory(poses, waypoints), sampling, PDMSimulator(sampling),
            PDMScorer(sampling, cfg), LogReplayTrafficAgents(sampling),
        )
        if states.shape != (41, 11) or not np.isfinite(states).all():
            raise ValueError("Invalid simulated states")
        row = frame.iloc[0]
        components = [float(row[key]) for key in METRICS.values()]
        return dict(log_name=cache.log_name, start_time=cache.timepoint.time_us * 1e-6,
                    frame_type=cache.scene_type, ego_simulated_states=states,
                    weighted_metrics=np.array(row["weighted_metrics"], dtype=float, copy=True),
                    weighted_metrics_array=np.array(row["weighted_metrics_array"], dtype=float, copy=True),
                    multiplicative_metrics_prod=float(row["multiplicative_metrics_prod"])), components

    return replay, official, sampling


def _score(job):
    path, poses = job
    try:
        replay, _, _ = _backend()
        with lzma.open(path, "rb") as stream:
            cache = pickle.load(stream)
        if Path(cache.file_path).parent.name != path.parent.name:
            raise ValueError("Wrong scene in metric cache")
        return replay(cache, poses)
    except Exception as exc:
        raise RuntimeError(f"Simulation failed for {path.parent.name}") from exc


def check_scores(components, ec, scores):
    """Verify that scores match the NAVSIM v2 EPDMS aggregation formula."""
    if not np.isfinite(components).all() or components.min() < 0 or components.max() > 1 + 1e-12:
        raise ValueError("Invalid NAVSIM submetrics")
    if not np.isin(ec[~np.isnan(ec)], [0, 1]).all():
        raise ValueError("Invalid EC values")
    gate = components[:, :4].prod(axis=1)
    single = gate * (components[:, 4:] @ [5., 5., 2., 2.]) / 14.
    expected = np.where(np.isnan(ec), single, 0.875 * single + 0.125 * gate * ec)
    if not np.allclose(scores, expected, rtol=0, atol=1e-12):
        raise RuntimeError("Scores disagree with the corrected submetrics. Check the v2 devkit revision.")


def aggregate(tokens, results, allow_subset=False):
    import pandas as pd

    _, official, sampling = _backend()
    rows, components = zip(*results)
    components = np.asarray(components, dtype=float)
    frame = pd.DataFrame(rows).assign(token=tokens)
    adjacent = official.infer_start_adjacent_mapping(frame)
    has_previous = np.array([token in adjacent for token in tokens])
    if not allow_subset and (frame.log_name.nunique() != 136 or has_previous.sum() != 10040):
        raise ValueError("Expected 136 NavTest logs and 10,040 adjacent pairs")
    print(f"Aggregating {len(tokens)} scenes and {has_previous.sum()} pairs", flush=True)
    if not has_previous.any():
        # A scene subset may contain no adjacent pairs to aggregate.
        frame["two_frame_extended_comfort"] = np.nan
    else:
        frame = official.create_scene_aggregators(adjacent, frame, sampling)
    final = official.compute_final_scores(frame)
    if final.token.tolist() != tokens:
        raise RuntimeError("The evaluator changed the list or order of scenes")
    ec = final.two_frame_extended_comfort.to_numpy(dtype=float)
    if not np.array_equal(~np.isnan(ec), has_previous):
        raise RuntimeError("EC coverage disagrees with the devkit's adjacent scene mapping")
    scores = final.score.to_numpy(dtype=float)
    check_scores(components, ec, scores)
    return components, ec, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metric-index", type=Path, required=True,
                        help="Trusted v2 metric cache directory or trusted token-to-path pickle")
    parser.add_argument("--navsim-root", type=Path, help="Checkout containing the v2 navsim package")
    parser.add_argument("--output", "--out", type=Path, required=True, help="New CSV path")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-subset", action="store_true", help="Allow a scene subset")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.navsim_root is not None:
        root = args.navsim_root.resolve()
        if not (root / "navsim").is_dir():
            parser.error("--navsim-root must contain the navsim directory")
        sys.path.insert(0, str(root))
    tokens, poses = load_predictions(args.predictions, args.allow_subset)
    paths = cache_paths(args.metric_index, tokens)
    _, official, _ = _backend()
    if args.navsim_root is not None and not Path(official.__file__).resolve().is_relative_to(root):
        raise RuntimeError("NAVSIM was imported from outside the requested checkout")
    scope = "Subset" if args.allow_subset else "NavTest"
    print(f"{scope} | replaying {len(tokens)} scenes with {args.workers} worker(s)", flush=True)
    jobs = zip(paths, poses)
    if args.workers == 1:
        results = list(map(_score, jobs))
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, item in enumerate(pool.map(_score, jobs, chunksize=4), 1):
                results.append(item)
                if i % 1000 == 0:
                    print(f"Replayed {i}/{len(tokens)}", flush=True)
    components, ec, scores = aggregate(tokens, results, args.allow_subset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["token", *METRICS, "EC", "epdms100"])
        for token, row, flag, score in zip(tokens, components, ec, scores):
            writer.writerow([token, *row, "" if np.isnan(flag) else int(flag), 100 * score])
    ec_mean = f"{100 * np.nanmean(ec):.12f}" if np.isfinite(ec).any() else "n/a"
    print(f"{scope} | corrected EPDMS x 100 = {100 * scores.mean():.12f} | EC x 100 = {ec_mean}")


if __name__ == "__main__":
    main()
