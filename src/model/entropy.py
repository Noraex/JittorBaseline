"""Voxel entropy for Stage-1 ScaleNet (ASDN models/utils.py get_entropy_B)."""

import numpy as np


def entropy_from_histogram(hist: np.ndarray) -> float:
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def get_entropy_B(point_clouds: np.ndarray, voxel_size: float = 0.01) -> np.ndarray:
    """
    point_clouds: (B, N, 3) numpy
    returns: (B, 1) entropy per batch item
    """
    if point_clouds.ndim == 2:
        point_clouds = point_clouds[None, ...]
    B = point_clouds.shape[0]
    ent = np.zeros((B, 1), dtype=np.float32)
    for b in range(B):
        pc = point_clouds[b]
        vmin = pc.min(axis=0)
        idx = ((pc - vmin) / voxel_size).astype(np.int32)
        uniq, counts = np.unique(idx, axis=0, return_counts=True)
        hist = counts.astype(np.float64)
        ent[b, 0] = entropy_from_histogram(hist)
    return ent
