"""One-step V-JEPA sampling and linear ranking for NAVSIM v1."""
import hashlib
from typing import Sequence

import numpy as np
from scipy.special import expit
import torch

ALPHA = 0.90
SEED = 42
CANDIDATES = 768
WEIGHTS = (0.5, 5.0, 0.25, 5.0, 1.0)
HEAD_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "history_comfort",
)


def draw_stream(tokens: Sequence[str], count: int, width: int) -> torch.Tensor:
    """One independent FP32 PCG64 draw per scene token."""
    if isinstance(tokens, (str, bytes)) or len(tokens) == 0:
        raise ValueError("Expected a nonempty batch of hexadecimal scene tokens")
    noise = np.empty((len(tokens), count, width), dtype=np.float32)
    for i, token in enumerate(tokens):
        key = hashlib.blake2b(
            f"{token}/new/{SEED}".encode("ascii"), digest_size=16, person=b"navtrain-v2"
        ).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
        rng.standard_normal(noise[i].shape, dtype=np.float32, out=noise[i])
    return torch.from_numpy(noise)


def make_noise(tokens: Sequence[str]) -> torch.Tensor:
    return draw_stream(tokens, CANDIDATES, 256)


@torch.no_grad()
def select_linear(logits: torch.Tensor, count: int, weights: Sequence[float]) -> torch.Tensor:
    """Rank all candidates by weighted predicted submetric probabilities."""
    if logits.ndim != 3 or logits.shape[1:] != (count, len(HEAD_NAMES)):
        raise ValueError(f"Expected raw NC, DAC, EP, TTC, COM logits of shape [B,{count},5]")
    p = expit(logits.to(device="cpu", dtype=torch.float64).numpy())
    nc, dac, ep, ttc, com = np.moveaxis(p, -1, 0)
    a, b, c, d, e = weights
    score = a * nc + b * dac + (c * ep + d * ttc + e * com)
    return torch.as_tensor(score.argmax(axis=1), device=logits.device, dtype=torch.long)


def select(logits: torch.Tensor) -> torch.Tensor:
    return select_linear(logits, CANDIDATES, WEIGHTS)
