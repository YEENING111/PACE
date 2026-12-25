"""Class-balanced unconditional reference trajectory vocabulary (13 maneuver classes)."""
import numpy as np
import torch

N_CLASSES = 13


class BalancedVocabulary:
    """Sample reference trajectories approximately uniformly across 13 maneuver classes."""

    def __init__(self, anchors_xy: torch.Tensor | np.ndarray, labels: np.ndarray | torch.Tensor,
                 sample_size: int = 32):
        xy = torch.as_tensor(anchors_xy, dtype=torch.float32).contiguous()
        cls = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
        if xy.ndim != 3 or xy.shape[1:] != (8, 2):
            raise ValueError("Expected reference trajectories with shape [V, 8, 2]")
        if cls.shape != (len(xy),) or cls.min() < 0 or cls.max() >= N_CLASSES:
            raise ValueError(f"Expected integer class labels in [0, {N_CLASSES - 1}]")
        self.xy = xy
        self.groups = tuple(torch.from_numpy(np.flatnonzero(cls == i)) for i in range(N_CLASSES))
        self.size = int(sample_size)
        self.base, self.extra = divmod(self.size, N_CLASSES)
        if self.size <= 0 or self.base + int(self.extra > 0) > min(len(g) for g in self.groups):
            raise ValueError(f"Cannot draw {self.size} class-balanced samples without replacement")

    @classmethod
    def from_files(cls, anchors_path, labels_path, sample_size: int = 32) -> "BalancedVocabulary":
        anchors = (torch.load(anchors_path, map_location="cpu", weights_only=True)
                   if str(anchors_path).endswith(".pt")
                   else np.load(anchors_path, allow_pickle=False))
        labels = np.load(labels_path, allow_pickle=False)
        return cls(anchors, labels, sample_size=sample_size)

    def sample_ids(self, *, generator: torch.Generator | None = None) -> torch.Tensor:
        order = torch.randperm(N_CLASSES, generator=generator).tolist()
        parts = []
        for rank, cls_id in enumerate(order):
            count = self.base + int(rank < self.extra)
            if not count:
                break
            ids = self.groups[cls_id]
            pick = torch.randperm(len(ids), generator=generator)[:count]
            parts.append(ids.index_select(0, pick))
        perm = torch.randperm(self.size, generator=generator)
        return torch.cat(parts).index_select(0, perm)

    def sample(self, batch_size: int | None = None, *,
               generator: torch.Generator | None = None) -> torch.Tensor:
        if batch_size is None:
            return self.xy.index_select(0, self.sample_ids(generator=generator))
        idx = torch.cat([self.sample_ids(generator=generator) for _ in range(batch_size)])
        return self.xy.index_select(0, idx).view(batch_size, self.size, 8, 2)


@torch.no_grad()
def assign_maneuver_classes(anchors_xy: torch.Tensor, vae) -> np.ndarray:
    """Partition a reference trajectory library into 13 classes using posterior means."""
    vae.eval()
    preds = []
    for chunk in anchors_xy.float().split(512):
        mu = vae.encode_xy(chunk)
        preds.append(vae.classifier(mu).argmax(dim=-1).cpu())
    return torch.cat(preds).numpy().astype(np.int64)
