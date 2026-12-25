"""Trajectory displacement conversions and geometric smoothness checks."""
import math

import torch


def to_displacement(xy: torch.Tensor) -> torch.Tensor:
    """Convert ego-frame waypoints [..., H, 2] to planar increments."""
    disp = torch.empty_like(xy)
    disp[..., 0, :] = xy[..., 0, :]
    disp[..., 1:, :] = xy[..., 1:, :] - xy[..., :-1, :]
    return disp


def from_displacement(disp: torch.Tensor) -> torch.Tensor:
    """Reconstruct ego-frame waypoints [..., H, 2] by cumulative summation."""
    return torch.cumsum(disp, dim=-2)


def smooth3(xy: torch.Tensor) -> torch.Tensor:
    """Endpoint-preserving three-point moving average on [N, H, 2] waypoints."""
    out = xy.clone()
    out[:, 1:-1] = (xy[:, :-2] + xy[:, 1:-1] + xy[:, 2:]) / 3.0
    return out


def zigzag_mask(trajs: torch.Tensor, min_seg: float = 0.5, flip_deg: float = 1.0) -> torch.Tensor:
    """Flag oscillatory trajectories with at least two heading-change sign flips."""
    seg = to_displacement(trajs)
    lengths = seg.norm(dim=-1)
    angles = torch.atan2(seg[..., 1], seg[..., 0])
    delta = (angles[:, 1:] - angles[:, :-1] + math.pi) % (2.0 * math.pi) - math.pi
    valid = (lengths[:, 1:] >= min_seg) & (lengths[:, :-1] >= min_seg)
    threshold = flip_deg * math.pi / 180.0
    signs = torch.sign(delta) * (delta.abs() > threshold) * valid
    flips = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(dim=1)
    return flips >= 2
