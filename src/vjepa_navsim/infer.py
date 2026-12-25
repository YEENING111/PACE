"""Image and ego-state inference. This process never opens a metric cache."""
import argparse
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .evaluate import NAVTEST_DIGEST
from .model import Planner
from .policy import make_noise

SUFFIXES = tuple(f"{cam}_{frame}.jpg" for cam in ("", "_l0", "_r0", "_b0")
                 for frame in ("his3", "his2", "his", "cur"))


def load_rgb(paths, output):
    for i, path in enumerate(paths):
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            raise OSError(f"Cannot read image {path}")
        small = cv2.resize(raw, (672, 384), interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise OSError(f"Cannot JPEG encode {path}")
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=output[i])


def read_resized(paths, output):
    """Accept either original flat JPEGs or an already resized Q90 cache."""
    for i, path in enumerate(paths):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Cannot read image {path}")
        if bgr.shape == (1080, 1920, 3):
            load_rgb([path], output[i:i+1])
            continue
        if bgr.shape != (384, 672, 3):
            raise ValueError(f"Expected an original 1920x1080 JPEG or a 672x384 JPEG cache at {path}")
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=output[i])


def metadata(path):
    with np.load(path, allow_pickle=False) as z:
        tokens = z["tokens"].astype(str)
        ego = z["ego"].astype(np.float32)
        paths = z["paths"].astype(str) if "paths" in z else None
    if tokens.ndim != 1 or not len(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("Scene tokens must form a nonempty unique vector")
    if any(not s or any(c not in "0123456789abcdefABCDEF" for c in s) for s in tokens):
        raise ValueError("Expected hexadecimal scene tokens")
    if not np.isfinite(ego).all() or ego.shape != (len(tokens), 20):
        raise ValueError("Invalid ego states")
    if paths is not None:
        if paths.shape != (len(tokens), 16):
            raise ValueError("Expected sixteen relative image paths per scene")
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths.flat):
            raise ValueError("Image paths must be relative to --images")
    order = np.argsort(tokens)
    return tokens[order], ego[order], paths[order] if paths is not None else None


def batches(groups, tokens, paths, root, workers, *, noise_fn=make_noise, image_fn=load_rgb):
    with ThreadPoolExecutor(workers) as io, ThreadPoolExecutor(1) as rng:
        queue = deque()

        def ready():
            ids, rgb, jobs, noise = queue.popleft()
            for job in jobs:
                job.result()
            return ids, rgb, noise.result()

        for ids in groups:
            rgb = torch.empty((len(ids), 16, 384, 672, 3), dtype=torch.uint8, pin_memory=True)
            arr = rgb.numpy()
            jobs = []
            for k, i in enumerate(ids):
                names = paths[i] if paths is not None else [tokens[i] + suffix for suffix in SUFFIXES]
                jobs.append(io.submit(image_fn, [root / p for p in names], arr[k]))
            queue.append((ids, rgb, jobs, rng.submit(noise_fn, tokens[ids])))
            if len(queue) == 2:
                yield ready()
        while queue:
            yield ready()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--max-batches", type=int, help="Limit batches per process")
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size or not 1 <= args.batch_size <= 32 or args.workers < 1:
        p.error("Check rank, world size, batch size and worker count")
    if args.max_batches is not None and args.max_batches < 1:
        p.error("--max-batches must be positive")
    tokens, ego, paths = metadata(args.metadata)
    cv2.setNumThreads(1)
    order = np.arange(len(tokens))
    groups = [order[j:j + args.batch_size] for j in range(0, len(tokens), args.batch_size)]
    groups = groups[args.rank::args.world_size][:args.max_batches]
    if not groups:
        p.error("No scenes assigned to this process")
    model = Planner(args.weights)
    outputs = []
    source = batches(groups, tokens, paths, args.images, args.workers,
                     image_fn=load_rgb if paths is not None else read_resized)
    for n, (ids, rgb, noise) in enumerate(source, 1):
        pred = model.predict(tokens[ids], rgb, torch.from_numpy(ego[ids]), noise=noise)
        outputs.append(dict(tokens=tokens[ids], **{k: a.cpu().numpy() for k, a in pred.items()}))
        if n == 1 or n % 100 == 0 or n == len(groups):
            print(f"Rank {args.rank} batch {n}/{len(groups)}", flush=True)
    write_predictions(outputs, args.output, full=False)


def write_predictions(parts, output, *, full=True):
    keys = ("tokens", "xy", "index", "logits")
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    tokens = data["tokens"]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate scene predictions")
    if full and hashlib.sha256("\n".join(sorted(tokens)).encode("ascii")).hexdigest() != NAVTEST_DIGEST:
        raise ValueError("Missing or unexpected NavTest scenes")
    order = np.argsort(tokens)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **{k: data[k][order] for k in keys})
    tmp.replace(output)
    print(f"Saved {len(tokens)} scenes to {output}", flush=True)


def merge():
    p = argparse.ArgumentParser(description="Combine disjoint GPU shards and verify complete NavTest coverage.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("parts", nargs="+", type=Path)
    args = p.parse_args()
    parts = []
    for path in args.parts:
        with np.load(path, allow_pickle=False) as z:
            parts.append(dict(z))
    write_predictions(parts, args.output)


if __name__ == "__main__":
    main()
