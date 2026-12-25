"""Generate V-JEPA proposals in reference shard order before causal EC selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
import torch

from .batches import batches
from .model import Planner


def read_view(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    small = cv2.resize(img, (672, 384), interpolation=cv2.INTER_LINEAR)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"JPEG encoding failed for {path}")
    return cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with np.load(args.metadata, allow_pickle=False) as data:
        tokens, ego, paths = (data[k] for k in ("tokens", "ego", "paths"))
    n = len(tokens)
    if not n or n != len(set(tokens)) or not np.array_equal(tokens, np.sort(tokens)):
        raise ValueError("Expected unique sorted tokens")
    if paths.shape != (n, 16) or ego.shape != (n, 20) or not np.isfinite(ego).all():
        raise ValueError("Invalid raw input metadata")
    if any(Path(s).is_absolute() or ".." in Path(s).parts for s in np.unique(paths)):
        raise ValueError("Unsafe relative image path")
    if not 0 <= args.rank < args.workers:
        raise ValueError("Expected 0 <= rank < world size")
    if not any(j % args.workers == args.rank for j, _, _ in batches(n)):
        raise ValueError("No shards assigned to this rank")
    args.output.mkdir(parents=True, exist_ok=True)
    model = Planner(args.weights)
    with ThreadPoolExecutor(max_workers=6) as io:
        for j, ids, seed in batches(n):
            if j % args.workers != args.rank:
                continue
            dst = args.output / f"{j:04d}.npz"
            if dst.exists():
                raise FileExistsError(f"Use a clean output directory: {dst}")
            rgb = torch.empty((len(ids), 16, 384, 672, 3), dtype=torch.uint8, pin_memory=True)
            a = rgb.numpy().reshape(-1, 384, 672, 3)
            for k, img in enumerate(io.map(read_view, (args.images/p for p in paths[ids].flat))):
                a[k] = img
            pred = model.predict(rgb, torch.from_numpy(ego[ids]), seed)
            columns = {k: v.detach().cpu().numpy() for k, v in pred.items()}
            with dst.open("xb") as f:
                np.savez(f, tokens=tokens[ids], ids=ids, seed=seed, **columns)
            if j < 4 or j % 25 == 0:
                print("Wrote", dst, flush=True)
            if args.first_only:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, help="Original sensor blob root")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", "--workers", dest="workers", type=int, default=1, help="Number of separate GPU processes")
    p.add_argument("--first-only", action="store_true", help="Process only the first shard")
    run(p.parse_args())


if __name__ == "__main__":
    main()
