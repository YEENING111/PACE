"""Run the four-frame DINOv2 planner from prepared metadata and images."""
import argparse
from pathlib import Path

import cv2
import torch

from .dino_model import Planner
from .dino_policy import make_noise
from .dino_prepare import groups, metadata
from .infer import batches, load_rgb, read_resized, write_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--max-batches", type=int, help="Limit batches per process")
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size or not 1 <= args.batch_size <= 24 or args.workers < 1:
        p.error("Check rank, world size, batch size and workers")
    if args.max_batches is not None and args.max_batches < 1:
        p.error("--max-batches must be positive")
    tokens, ego, paths, rig, cal = metadata(args.metadata)
    cv2.setNumThreads(1)
    schedule = groups(len(tokens), args.batch_size)[args.rank::args.world_size][:args.max_batches]
    if not schedule:
        p.error("No batches assigned to this rank")
    planner = Planner(args.weights)
    source = batches(schedule, tokens, paths, args.images, args.workers, noise_fn=make_noise,
                     image_fn=load_rgb if paths is not None else read_resized)
    outputs = []
    for n, (ids, rgb, noise) in enumerate(source, 1):
        pred = planner.predict(tokens[ids], rgb, torch.from_numpy(ego[ids]), cal[rig[ids]], noise=noise)
        outputs.append(dict(tokens=tokens[ids], **{k: a.cpu().numpy() for k, a in pred.items()}))
        if n == 1 or n % 10 == 0 or n == len(schedule):
            print(f"Rank {args.rank} batch {n}/{len(schedule)}", flush=True)
    write_predictions(outputs, args.output, full=args.world_size == 1 and args.max_batches is None)


if __name__ == "__main__":
    main()
