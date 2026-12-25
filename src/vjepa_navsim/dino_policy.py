"""Single-pass DINOv2 sampling and linear trajectory ranking for NAVSIM v1."""
from typing import Sequence

import torch

from .policy import ALPHA, draw_stream, select_linear

WIDTH = 384
CANDIDATES = 1536
WEIGHTS = (1.0, 5.0, 0.1, 5.0, 1.0)


def make_noise(tokens: Sequence[str]) -> torch.Tensor:
    """Return one [B,1536,384] FP32 draw keyed by scene token and seed 42."""
    return draw_stream(tokens, CANDIDATES, WIDTH)


def select(logits: torch.Tensor) -> torch.Tensor:
    """Rank candidates with the DINOv2 submetric weights."""
    return select_linear(logits, CANDIDATES, WEIGHTS)
