"""Preserve proposal seeds across different worker counts."""
import numpy as np


def batches(n):
    for start in range(0, n, 96):
        for lane in range(4):
            ids = np.arange(start + lane, min(start + 96, n), 4)
            if len(ids):
                j = 4 * (start // 96) + lane
                yield j, ids, 20261221004 + j
