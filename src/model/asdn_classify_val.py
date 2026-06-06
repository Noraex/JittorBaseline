"""ASDN Classify 验证：patch_based_shang（models/classify.py）."""

import jittor as jt
import numpy as np

from .entropy import get_entropy_B
from .vm import farthest_point_sampling, knn_points


@jt.no_grad()
def patch_based_shang(scale_net, pcl_noisy, pcl_clean, patch_size=1000, seed_k=5, seed_k_alpha=10):
    """
    返回 patch 级熵比预测与 GT 的 MAE 相关量。
    pcl_noisy/clean: (N,3)
    """
    pcl_noisy = jt.array(pcl_noisy).squeeze()
    pcl_clean = jt.array(pcl_clean).squeeze()
    while pcl_noisy.ndim > 2:
        pcl_noisy = pcl_noisy.squeeze(0)
        pcl_clean = pcl_clean.squeeze(0)

    N = pcl_noisy.shape[0]
    pcl_noisy_b = pcl_noisy.unsqueeze(0)
    pcl_clean_b = pcl_clean.unsqueeze(0)
    num_patches = max(int(seed_k * N / patch_size), 1)

    seed_pnts, indices = farthest_point_sampling(pcl_noisy_b, num_patches)
    seed_clean = pcl_clean_b[0][indices[0]].unsqueeze(0)

    _, _, patches = knn_points(seed_pnts, pcl_noisy_b, patch_size)
    _, _, patches_clean = knn_points(seed_clean, pcl_clean_b, patch_size)
    patches = patches[0]
    patches_clean = patches_clean[0]
    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    seed_clean_exp = seed_clean.squeeze().unsqueeze(1).broadcast(patches_clean.shape)
    patches_clean = patches_clean - seed_clean_exp

    patch_step = max(int(N / (seed_k_alpha * patch_size)), 1)
    pre_list = []
    i = 0
    while i < num_patches:
        curr = patches[i : i + patch_step]
        rho, _ = scale_net(curr, None)
        pre_list.append(rho)
        i += patch_step
    pre_scale = jt.concat(pre_list, dim=0)

    shang_clean = get_entropy_B(patches_clean.numpy())
    shang_noise = get_entropy_B(patches.numpy())
    scale_gt = shang_noise / (shang_clean + 1e-8)
    scale_gt_jt = jt.array(scale_gt.astype(np.float32))
    mae = jt.abs(pre_scale.reshape(-1) - scale_gt_jt.reshape(-1)).mean()
    return mae, pre_scale, scale_gt_jt
