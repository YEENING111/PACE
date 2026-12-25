"""Datasets and image loaders for PACE staged training."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..infer import SUFFIXES, load_rgb, read_resized
from ..v2.infer import read_view as read_view_v2
from .vocab import BalancedVocabulary


def load_scene_rgb(root: Path, token: str, paths: np.ndarray | None,
                   jpeg_quality: int = 90) -> torch.Tensor:
    """Load sixteen [384, 672, 3] uint8 RGB frames for one scene."""
    out = np.empty((16, 384, 672, 3), dtype=np.uint8)
    files = [root / p for p in paths] if paths is not None else [root / (token + s) for s in SUFFIXES]
    if paths is None:
        read_resized(files, out)
    elif jpeg_quality == 95:
        for i, f in enumerate(files):
            out[i] = read_view_v2(f)
    else:
        load_rgb(files, out)
    return torch.from_numpy(out)


class ScorerRolloutDataset(Dataset):
    """Stage 2 dataset combining scene observations with simulation-labeled rollouts."""

    def __init__(self, metadata_npz: Path, rollouts_dir: Path, images_root: Path,
                 num_candidates: int = 512, jpeg_quality: int = 90):
        with np.load(metadata_npz, allow_pickle=False) as z:
            self.tokens = z["tokens"].astype(str).tolist()
            self.ego = z["ego"].astype(np.float32)
            self.paths = z["paths"].astype(str) if "paths" in z else None
            self.rig = z["rig"].astype(np.int64) if "rig" in z else None
            self.cal = z["cal"].astype(np.float64) if "cal" in z else None
        self.rollouts_dir = Path(rollouts_dir)
        self.images_root = Path(images_root)
        self.num_candidates = int(num_candidates)
        self.jpeg_quality = int(jpeg_quality)

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        token = self.tokens[index]
        rgb = load_scene_rgb(self.images_root, token,
                             None if self.paths is None else self.paths[index],
                             jpeg_quality=self.jpeg_quality)
        archive = self.rollouts_dir / f"{token}.npz"
        with np.load(archive, allow_pickle=False) as r:
            xy = torch.from_numpy(r["xy"].astype(np.float32))
            subs = torch.from_numpy(r["subs"].astype(np.float32))
            scores = torch.from_numpy(r["scores"].astype(np.float32))
        if len(xy) > self.num_candidates:
            pick = torch.randperm(len(xy))[:self.num_candidates]
            xy, subs, scores = xy[pick], subs[pick], scores[pick]
        item = {
            "token": token,
            "rgb": rgb,
            "ego": torch.from_numpy(self.ego[index]),
            "xy": xy,
            "subs": subs,
            "scores": scores,
        }
        if self.cal is not None and self.rig is not None:
            item["cal"] = torch.from_numpy(self.cal[self.rig[index]])
        return item


class PositivePoolDataset(Dataset):
    """Stage 1 / Stage 3 dataset pairing scenes with certified positive pools and 13-class references."""

    def __init__(self, metadata_npz: Path, images_root: Path, vocab: BalancedVocabulary,
                 pool_bank_npz: Path | None = None, max_positives: int = 31,
                 jpeg_quality: int = 90):
        with np.load(metadata_npz, allow_pickle=False) as z:
            self.tokens = z["tokens"].astype(str).tolist()
            self.ego = z["ego"].astype(np.float32)
            self.gt = z["gt"][:, :, :2].astype(np.float32)
            self.paths = z["paths"].astype(str) if "paths" in z else None
            self.rig = z["rig"].astype(np.int64) if "rig" in z else None
            self.cal = z["cal"].astype(np.float64) if "cal" in z else None
        if self.gt.shape != (len(self.tokens), 8, 2):
            raise ValueError("Expected ground-truth waypoints [N, 8, 2] in metadata archive")
        self.images_root = Path(images_root)
        self.vocab = vocab
        self.max_positives = int(max_positives)
        self.jpeg_quality = int(jpeg_quality)
        self.offsets = None
        self.pool_xy = None
        if pool_bank_npz is not None:
            with np.load(pool_bank_npz, allow_pickle=False) as bank:
                bank_tokens = bank["tokens"].astype(str).tolist()
                if bank_tokens != self.tokens:
                    raise ValueError("Positive pool token order differs from metadata")
                self.offsets = bank["offsets"].astype(np.int64)
                self.pool_xy = bank["xy"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.tokens)

    def sample_anchors(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        total = 1 + self.max_positives
        cond = torch.zeros((total, 8, 2), dtype=torch.float32)
        valid = torch.zeros((total,), dtype=torch.bool)
        cond[0] = torch.from_numpy(self.gt[index])
        valid[0] = True
        if self.offsets is not None and self.pool_xy is not None:
            lo, hi = int(self.offsets[index]), int(self.offsets[index + 1])
            count = hi - lo
            if count > 0:
                rows = self.pool_xy[lo:hi]
                take = min(self.max_positives, count)
                pick = torch.randperm(count)[:take].numpy()
                cond[1:1 + take] = torch.from_numpy(rows[pick])
                valid[1:1 + take] = True
        return cond, valid

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        token = self.tokens[index]
        rgb = load_scene_rgb(self.images_root, token,
                             None if self.paths is None else self.paths[index],
                             jpeg_quality=self.jpeg_quality)
        cond, valid = self.sample_anchors(index)
        item = {
            "token": token,
            "rgb": rgb,
            "ego": torch.from_numpy(self.ego[index]),
            "gt": torch.from_numpy(self.gt[index]),
            "cond": cond,
            "valid": valid,
            "unc": self.vocab.sample(),
        }
        if self.cal is not None and self.rig is not None:
            item["cal"] = torch.from_numpy(self.cal[self.rig[index]])
        return item
