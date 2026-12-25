"""Camera ray features for DINO scoring, derived from the current calibration."""
from functools import lru_cache

import cv2
import numpy as np
import torch


RAY_DIM = 24


@lru_cache(maxsize=2)
def _pixels(step):
    # Undo the four-pixel vertical padding and OpenCV half-pixel resize.
    u = (np.arange(672 // step) + 0.5) * step * 1920 / 672 - 0.5
    v = ((np.arange(392 // step) + 0.5) * step - 4) * 1080 / 384 - 0.5
    return np.stack(np.meshgrid(u, v, indexing="xy"), axis=-1).reshape(-1, 2)


def _features(camera, uv):
    intrinsic = camera[:9].reshape(3, 3)
    rotation = camera[9:18].reshape(3, 3)
    translation = camera[18:21]
    distortion = camera[21:]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0.999:
        raise ValueError("Invalid camera-to-ego rotation")
    if intrinsic[0, 1] != 0 or intrinsic[1, 0] != 0 or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Expected positive focal lengths and zero skew")
    k1, k2, p1, p2, k3 = distortion
    focal = np.array([intrinsic[0, 0], intrinsic[1, 1]])
    xd, yd = ((uv - intrinsic[:2, 2]) / focal).T
    x, y = xd, yd
    # Invert the five-parameter Brown-Conrady model in float64.
    for _ in range(40):
        rr = x * x + y * y
        radial = 1 + rr * (k1 + rr * (k2 + rr * k3))
        dx = 2 * p1 * x * y + p2 * (rr + 2 * x * x)
        dy = p1 * (rr + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / radial, (yd - dy) / radial
    xyz = np.column_stack((x, y, np.ones(len(x))))
    back = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), intrinsic, distortion)[0].reshape(-1, 2)
    error = np.max(np.linalg.norm(back - uv, axis=-1))
    if not np.isfinite(error) or error >= 0.05:
        raise ValueError(f"Camera reprojection error {error:.5f} pixels")
    direction = xyz @ rotation.T
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    moment = np.cross(translation, direction) / 2
    phase = (np.pi * direction[:, :, None] * np.array([1.0, 2.0, 4.0])).reshape(len(x), -1)
    return np.column_stack((direction, moment, np.sin(phase), np.cos(phase))).astype(np.float32)


@lru_cache(maxsize=32)
def _rig(key):
    rig = np.frombuffer(key, dtype=np.float64).reshape(4, 26)
    return tuple(
        torch.from_numpy(np.concatenate([_features(camera, _pixels(step)) for camera in rig]))
        for step in (14, 28)
    )


def ray_tables(calibration):
    """Return fine [B,5376,24] and coarse [B,1344,24] CPU ray tensors.

    Each F0/L0/R0/B0 camera supplies the flattened 3x3 intrinsic matrix, 3x3
    sensor-to-ego rotation, translation and five distortion parameters, in order.
    """
    if torch.is_tensor(calibration):
        calibration = calibration.detach().cpu().numpy()
    batch = np.asarray(calibration, dtype=np.float64)
    if batch.ndim != 3 or batch.shape[1:] != (4, 26) or not len(batch) or not np.isfinite(batch).all():
        raise ValueError("Expected finite [B,4,26] calibration")
    pairs = [_rig(rig.tobytes()) for rig in batch]
    return tuple(torch.stack(items) for items in zip(*pairs))
