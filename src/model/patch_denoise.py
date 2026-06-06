"""ASDN-style patch denoising (1-step forward, stitch), Jittor."""

from math import ceil
from typing import Protocol

import jittor as jt

from .vm import farthest_point_sampling, knn_points


class DenoiseStepModel(Protocol):
    def denoise_patches(self, patches: jt.Var) -> jt.Var:
        """patches (B, M, 3) seed-relative -> denoised (B, M, 3)."""


@jt.no_grad()
def patch_based_denoise_asdn(
    model: DenoiseStepModel,
    pcl_noisy: jt.Var,
    patch_size: int = 1000,
    seed_k: int = 6,
    seed_k_alpha: int = 10,
) -> jt.Var:
    """
    Match ASDN denoiseCD.patch_based_denoise: 1-step denoise per patch batch.
    pcl_noisy: (N, 3)
    """
    assert pcl_noisy.ndim == 2
    N, _ = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    num_patches = max(num_patches, 1)
    pcl = pcl_noisy.unsqueeze(0)

    seed_pnts, _ = farthest_point_sampling(pcl, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl, patch_size)
    patches = patches[0]
    patch_dists = patch_dists[0]
    point_idxs = point_idxs[0]

    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)

    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]
    weights = jt.exp(-all_dists)
    best_weights_idx, _ = jt.argmax(weights, dim=0)

    patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    patch_step = max(patch_step, 1)
    denoised_list = []
    i = 0
    while i < num_patches:
        curr = patches[i : i + patch_step]
        out = model.denoise_patches(curr)
        denoised_list.append(out)
        i += patch_step
    patches_denoised = jt.concat(denoised_list, dim=0)
    patches_denoised = patches_denoised + seed_expand

    pcl_out = []
    for pidx in range(N):
        patch_id = int(best_weights_idx[pidx].item())
        mask = point_idxs[patch_id] == pidx
        pcl_out.append(patches_denoised[patch_id][mask])
    pcl_out = jt.concat(pcl_out, dim=0)
    while pcl_out.shape[0] < N:
        pcl_out = jt.concat([pcl_out, pcl_out[-1:]], dim=0)
    return pcl_out[:N]
