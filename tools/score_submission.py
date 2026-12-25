"""Replay a trusted submission with NAVSIM v1.1's unmodified submission runner."""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import pickle
import tempfile
from pathlib import Path

import navsim
import numpy as np
import pandas as pd
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.common.dataloader import MetricCacheLoader
from navsim.planning.script.run_pdm_score_from_submission import run_pdm_score

CONFIG = Path(navsim.__file__).resolve().parent / "planning/script/config"
PARAMS = CONFIG / "pdm_scoring/default_scoring_parameters.yaml"
SPLIT = CONFIG / "common/train_test_split/scene_filter/navtest.yaml"


def replay(job):
    submission, paths = job
    cfg = OmegaConf.load(PARAMS)
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    if simulator.proposal_sampling != scorer.proposal_sampling:
        raise ValueError("Simulator and scorer use different sampling")
    # Give each CPU process a disjoint list of existing cache paths.
    # All processes read the same complete submission with the upstream loader.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "metadata").mkdir()
        lines = ["file_name"] + [str(p) for p in paths]
        (root / "metadata/paths.csv").write_text("\n".join(lines) + "\n")
        with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink):
            frame = run_pdm_score(submission, simulator, scorer, root)
        if frame is None or len(frame) != len(paths) or not frame["valid"].all():
            raise RuntimeError("Submission replay failed for one or more scenes")
        return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--metric-cache", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    expected = set(yaml.safe_load(SPLIT.read_text())["tokens"])
    cache = MetricCacheLoader(args.metric_cache)
    with args.submission.open("rb") as f:
        runs = pickle.load(f)["predictions"]
    if not (len(expected) == 12146 and len(runs) == 1 and set(runs[0]) == expected == set(cache.tokens)):
        raise ValueError("Expected exactly one policy and the complete NavTest split")
    paths = [Path(cache.metric_cache_paths[t]).resolve() for t in sorted(expected)]
    if not all(p.is_file() and p.parent.name == t for p, t in zip(paths, sorted(expected))):
        raise ValueError("Check paths in the metric cache metadata CSV")
    if not 1 <= args.workers <= len(paths):
        raise ValueError("Invalid worker count")
    tasks = [(args.submission, paths[i::args.workers]) for i in range(args.workers)]
    if args.workers == 1:
        frames = [replay(tasks[0])]
    else:
        with mp.get_context("fork").Pool(args.workers) as pool:
            frames = pool.map(replay, tasks)
    rows = pd.concat(frames, ignore_index=True).sort_values("token")
    if not (len(rows) == len(expected) and set(rows.token) == expected
            and np.isfinite(rows.score).all() and rows.score.between(0.0, 1.0).all()):
        raise ValueError("Invalid replay output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False)
    print(json.dumps(dict(count=len(rows), zero=int((rows.score == 0).sum()),
                          mean_pdms100=float(100 * rows.score.mean())), indent=2))


if __name__ == "__main__":
    main()
