"""ASDN datasets/patch.py：patch_ratio + KNN 对齐 clean/noisy 索引."""

import numpy as np
import jittor as jt


def _knn_points(x, y, k):
    dist = ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).sum(-1)
    dist_k, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    B = x.shape[0]
    nn = jt.stack([y[b][idx[b]] for b in range(B)], dim=0)
    return dist_k, idx, nn


def make_patches_for_pcl_pair(pcl_A, pcl_B, patch_size, num_patches, ratio=1.2):
    """
    pcl_A: noisy (N,3), pcl_B: clean (M,3)
    返回 pat_A, pat_B (P,M,3), seed_pnts (1,P,3), seed_idx (P,)
    """
    if isinstance(pcl_A, jt.Var):
        pcl_A_np = pcl_A.numpy()
    else:
        pcl_A_np = np.asarray(pcl_A, dtype=np.float32)
    if isinstance(pcl_B, jt.Var):
        pcl_B_np = pcl_B.numpy()
    else:
        pcl_B_np = np.asarray(pcl_B, dtype=np.float32)

    N = pcl_A_np.shape[0]
    P = min(num_patches, N)
    seed_idx = np.random.permutation(N)[:P]
    seed_pnts_np = pcl_A_np[seed_idx]

    seed_jt = jt.array(seed_pnts_np.reshape(1, P, 3).astype(np.float32))
    noisy_jt = jt.array(pcl_A_np.reshape(1, -1, 3).astype(np.float32))
    clean_jt = jt.array(pcl_B_np.reshape(1, -1, 3).astype(np.float32))

    _, idx_A, pat_A = _knn_points(seed_jt, noisy_jt, patch_size)
    pat_A = pat_A[0].numpy()
    idx_A = idx_A[0].numpy().astype(np.int64)
    pat_B = pcl_B_np[idx_A]

    seed_pnts = seed_pnts_np.reshape(1, P, 3)
    return pat_A, pat_B, seed_pnts, seed_idx
