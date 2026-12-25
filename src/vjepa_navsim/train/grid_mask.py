"""GridMask spatial dropout augmentation for multi-view camera inputs."""
import cv2
import numpy as np
import torch
from torch import nn


class GridMask(nn.Module):
    def __init__(self, use_h=True, use_w=True, rotate=1, offset=False,
                 ratio=0.5, mode=1, prob=0.7):
        super().__init__()
        self.use_h = use_h
        self.use_w = use_w
        self.rotate = rotate
        self.offset = offset
        self.ratio = ratio
        self.mode = mode
        self.prob = prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or np.random.rand() > self.prob:
            return x
        shape = x.shape
        h, w = shape[-2], shape[-1]
        flat = x.reshape(-1, h, w)
        hh, ww = int(1.5 * h), int(1.5 * w)
        d = np.random.randint(2, h)
        band = min(max(int(d * self.ratio + 0.5), 1), d - 1)
        mask = np.ones((hh, ww), dtype=np.float32)
        st_h, st_w = np.random.randint(d), np.random.randint(d)
        if self.use_h:
            for i in range(hh // d):
                s = d * i + st_h
                mask[s:min(s + band, hh), :] = 0.0
        if self.use_w:
            for i in range(ww // d):
                s = d * i + st_w
                mask[:, s:min(s + band, ww)] = 0.0
        if self.rotate > 1:
            angle = float(np.random.randint(self.rotate))
            mat = cv2.getRotationMatrix2D((ww * 0.5, hh * 0.5), angle, 1.0)
            mask = cv2.warpAffine(mask, mat, (ww, hh), flags=cv2.INTER_NEAREST)
        y0, x0 = (hh - h) // 2, (ww - w) // 2
        cropped = mask[y0:y0 + h, x0:x0 + w]
        tensor_mask = torch.as_tensor(cropped, dtype=x.dtype, device=x.device)
        if self.mode == 1:
            tensor_mask = 1.0 - tensor_mask
        out = flat * tensor_mask.unsqueeze(0)
        if self.offset:
            noise = torch.as_tensor(2.0 * (np.random.rand(h, w) - 0.5), dtype=x.dtype, device=x.device)
            out = out + noise.unsqueeze(0) * (1.0 - tensor_mask.unsqueeze(0))
        return out.reshape(shape)
