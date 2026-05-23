from math import ceil
from typing import Dict, List

import jittor as jt
import numpy as np

from .feature import FeatureExtraction, Decoder
from .spec import ModelSpec

from ..data.asset import Asset

def get_random_indices(n, m):
    assert m < n
    idx = np.random.permutation(n)[:m]
    return jt.array(idx).int32()

class VelocityModule(ModelSpec):
    
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        
        cfg = self.model_config
        # geometry
        self.frame_knn = cfg['frame_knn']
        self.num_train_points = cfg['num_train_points']
        
        # score-matching
        self.dsm_sigma = cfg['dsm_sigma']
        self.predict_num_steps = cfg.get('predict_num_steps', 1)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_seed_k = cfg.get('predict_seed_k', 6)
        self.predict_seed_k_alpha = cfg.get('predict_seed_k_alpha', 1)
        self.cd_loss_weight = cfg.get('cd_loss_weight', 0.0)
        self.cd_loss_points = cfg.get('cd_loss_points', self.num_train_points)
        
        # networks
        self.encoder = FeatureExtraction(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=cfg['feat_embedding_dim']
        )
        
        self.decoder = Decoder(
            z_dim=self.encoder.embedding_dim,
            dim=3,
            out_dim=3,
            hidden_size=cfg['decoder_hidden_dim'],
        )
    
    def get_supervised_loss(self, pc_noisy, pc_mix, pc_clean):
        """
        pcl_noisy: (B, N, 3)
        pcl_clean: (B, N, 3)
        """
        B, N_noisy, d = pc_mix.shape
        
        pnt_idx = get_random_indices(N_noisy, self.num_train_points)
        
        # Feature extraction
        feat = self.encoder(pc_mix)  # (B, N, F)
        F_dim = feat.shape[2]
        
        # gather supervised points
        feat = feat[:, pnt_idx, :]
        pc_noisy = pc_noisy[:, pnt_idx, :]
        pc_mix = pc_mix[:, pnt_idx, :]
        pc_clean = pc_clean[:, pnt_idx, :]
        
        # target
        grad_dir_t_target = pc_clean - pc_noisy
        
        # decoder
        pred_dir = self.decoder(
            c=feat.reshape(-1, F_dim)
        ).reshape(B, len(pnt_idx), d) # type: ignore
        
        loss = (((pred_dir - grad_dir_t_target) ** 2.0) / self.dsm_sigma).sum(dim=-1).mean()

        if self.cd_loss_weight > 0:
            pred_clean = pc_noisy + pred_dir
            if self.cd_loss_points < len(pnt_idx):
                cd_idx = get_random_indices(len(pnt_idx), self.cd_loss_points)
                pred_clean_cd = pred_clean[:, cd_idx, :]
                pc_clean_cd = pc_clean[:, cd_idx, :]
            else:
                pred_clean_cd = pred_clean
                pc_clean_cd = pc_clean
            cd_loss = chamfer_distance(pred_clean_cd, pc_clean_cd)
            loss = loss + self.cd_loss_weight * (cd_loss / self.dsm_sigma)
        
        return loss

    def denoise_langevin_dynamics(self, pcl_noisy, num_steps: int=4):
        """
        pcl_noisy: (B, N, 3)
        """
        B, N, d = pcl_noisy.shape
        with jt.no_grad():
            pcl_next = pcl_noisy.clone()
            for it in range(num_steps):
                feat = self.encoder(pcl_next)  # (B, N, F)
                F_dim = feat.shape[2]
                
                pred_dir = self.decoder(
                    c=feat.reshape(-1, F_dim)
                ).reshape(B, N, d)
                
                pcl_next = pcl_next + (1.0 / num_steps) * pred_dir
        return pcl_next, None
    
    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch['pc_noisy'].shape[-2]
        pc_noisy = batch['pc_noisy'].reshape(-1, patch_size, 3)
        pc_mix = batch['pc_mix'].reshape(-1, patch_size, 3)
        pc_clean = batch['pc_clean'].reshape(-1, patch_size, 3)
        loss = self.get_supervised_loss(
            pc_noisy=pc_noisy,
            pc_mix=pc_mix,
            pc_clean=pc_clean,
        )
        return {"loss": loss}
    
    def execute(self, **kwargs) -> Dict: # type: ignore
        return self.training_step(**kwargs)
    
    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch['pc_noisy']
        assert pc_noisy_batch.ndim == 3
        
        num_steps = self.predict_num_steps
        res = []
        for i, pc_noisy in enumerate(pc_noisy_batch):
            pc_next = pc_noisy
            for it in range(num_steps):
                pc_next = patch_based_denoise(
                    model=self,
                    pcl_noisy=pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                )
            # # cd will be calculated as:
            # print(chamfer_distance_unit_sphere(pc_next.unsqueeze(0), batch['pc_clean'][i].unsqueeze(0)))
            pc_denoised = pc_next.detach().numpy()
            res.append({"pc_denoised": pc_denoised})
        return res
    
    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    "pc_noisy": b.meta['pc_noisy'], # (num_patches, patch_size, 3)
                    "pc_clean": b.meta['pc_clean'],
                    "pc_mix": b.meta['pc_mix'],
                })
            else:
                d = {
                    "pc_noisy": b.sampled_vertices_noisy, # (N, 3)
                }
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res

def farthest_point_sampling(pcls, num_pnts):
    """
    pcls: (B, N, 3)
    return:
        sampled: (B, num_pnts, 3)
        indices: (B, num_pnts)
    """
    B, N, _ = pcls.shape
    sampled = []
    indices = []
    for b in range(B):
        pts = pcls[b]  # (N, 3)
        selected = []
        dist = jt.ones((N,)) * 1e10
        farthest = 0
        for i in range(num_pnts):
            selected.append(farthest)
            centroid = pts[farthest]  # (3,)
            d = ((pts - centroid) ** 2).sum(dim=1)
            dist = jt.minimum(dist, d)
            farthest, _ = jt.argmax(dist, dim=-1)
            farthest = farthest.item()
        idx = jt.array(selected).int32()
        sampled.append(pts[idx][None, ...])
        indices.append(idx[None, ...])
    sampled = jt.concat(sampled, dim=0)
    indices = jt.concat(indices, dim=0)
    return sampled, indices

def knn_points(x, y, k):
    """
    x: (B, P, 3)
    y: (B, N, 3)
    return:
        dist: (B, P, k)
        idx:  (B, P, k)
        nn:   (B, P, k, 3)
    """
    dist = ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).sum(-1)
    dist_k, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    B = x.shape[0]
    nn = []
    for b in range(B):
        nn.append(y[b][idx[b]])
    nn = jt.stack(nn, dim=0)
    return dist_k, idx, nn

def patch_based_denoise(model: VelocityModule, pcl_noisy, patch_size=1000, seed_k=6, seed_k_alpha=1) -> jt.Var:
    """
    pcl_noisy: (N, 3)
    Returns denoised point cloud with same number of points as input.
    
    Fixed version: tracks point-to-patch assignment to prevent dropped points.
    """
    assert len(pcl_noisy.shape) == 2
    
    N, d = pcl_noisy.shape
    num_patches = int(seed_k * N / patch_size)
    pcl_noisy = pcl_noisy.unsqueeze(0)  # (1, N, 3)
    
    seed_pnts, seed_idx = farthest_point_sampling(pcl_noisy, num_patches)
    patch_dists, point_idxs, patches = knn_points(seed_pnts, pcl_noisy, patch_size)
    
    patches = patches[0]              # (P, M, 3)
    patch_dists = patch_dists[0]      # (P, M)
    point_idxs = point_idxs[0]        # (P, M) - indices of points in each patch
    
    seed_expand = seed_pnts.squeeze().unsqueeze(1).broadcast(patches.shape)
    patches = patches - seed_expand
    
    # Normalize distances for weight computation
    patch_dists = patch_dists / (patch_dists[:, -1:].broadcast(patch_dists.shape) + 1e-8)
    
    # Build distance matrix and compute patch assignment for each point
    all_dists = jt.ones((num_patches, N)) * 1e10
    for i in range(num_patches):
        all_dists[i][point_idxs[i]] = patch_dists[i]
        
    weights = jt.exp(-all_dists)
    best_weights_idx, _ = jt.argmax(weights, dim=0)  # (N,) - best patch for each point
    
    # CRITICAL FIX: Build a mapping from (patch_id, local_idx) -> original_point_idx
    # This ensures every point gets included in exactly one patch's output
    # For each patch, track which original points belong to it (based on best_weights_idx)
    patch_point_map = []  # List of (patch_id, local_indices, original_indices)
    for patch_id in range(num_patches):
        # Find all points that should use this patch
        mask = (best_weights_idx == patch_id)  # (N,)
        point_indices_global = jt.arange(N)[mask]  # Original point indices assigned to this patch
        
        # Find where these points appear in this patch's KNN list
        # point_idxs[patch_id] is (M,) containing KNN indices
        local_indices_list = []
        global_indices_list = []
        
        # For efficiency, we use the fact that point_idxs[patch_id] contains the KNN
        # We need to find: for each global point assigned to this patch, where is it in the KNN?
        for local_idx in range(patch_size):
            global_idx = point_idxs[patch_id][local_idx].item()
            # Check if this point is assigned to this patch
            if best_weights_idx[global_idx].item() == patch_id:
                local_indices_list.append(local_idx)
                global_indices_list.append(global_idx)
        
        patch_point_map.append((patch_id, local_indices_list, global_indices_list))
    
    # Denoise all patches
    patches_denoised = []
    i = 0
    patch_step = int(ceil(N / (seed_k_alpha * patch_size)))
    assert patch_step > 0
    while i < num_patches:
        curr = patches[i:i+patch_step]
        try:
            out, _ = model.denoise_langevin_dynamics(curr)
        except Exception as e:
            print("Denoise error:", e)
            return None
        patches_denoised.append(out)
        i += patch_step
    
    patches_denoised = jt.concat(patches_denoised, dim=0)  # (P, M, 3)
    patches_denoised = patches_denoised + seed_expand
    
    # Gather denoised points using the patch_point_map
    # Pre-allocate output array
    pcl_out_numpy = np.zeros((N, 3), dtype=np.float32)
    
    for patch_id, local_indices, global_indices in patch_point_map:
        if len(local_indices) > 0:
            # Get denoised points from this patch at the local indices
            denoised_patch = patches_denoised[patch_id].numpy()
            for local_idx, global_idx in zip(local_indices, global_indices):
                pcl_out_numpy[global_idx] = denoised_patch[local_idx]
    
    # Handle any points that weren't assigned (fallback: use original noisy point)
    for pidx in range(N):
        if np.all(pcl_out_numpy[pidx] == 0):
            # Find which patch this point originally belonged to
            patch_id = best_weights_idx[pidx].item()
            # Find its position in that patch
            for local_idx in range(patch_size):
                if point_idxs[patch_id][local_idx].item() == pidx:
                    pcl_out_numpy[pidx] = patches_denoised[patch_id][local_idx].numpy()
                    break
            else:
                # Last resort: use original point
                pcl_out_numpy[pidx] = pcl_noisy[0][pidx].numpy()
    
    pcl_out = jt.array(pcl_out_numpy)
    return pcl_out









def normalize_sphere(pc, radius=1.0):
    """
    pc: (B, N, 3)
    """
    p_max = jt.max(pc, dim=-2, keepdims=True)
    p_min = jt.min(pc, dim=-2, keepdims=True)
    center = (p_max + p_min) / 2.0
    pc = pc - center
    scale = jt.sqrt((pc ** 2).sum(dim=-1, keepdims=True))
    scale = jt.max(scale, dim=-2, keepdims=True) / radius
    pc = pc / (scale + 1e-8)
    return pc, center, scale


def normalize_std(pc, std=1.0):
    """
    pc: (B, N, 3)
    """
    center = jt.mean(pc, dim=-2, keepdims=True)
    pc = pc - center
    scale = pc.reshape(pc.shape[0], -1).std(dim=-1)
    scale = scale.reshape(pc.shape[0], 1, 1) / std
    pc = pc / (scale + 1e-8)
    return pc, center, scale


def normalize_pcl(pc, center, scale):
    return (pc - center) / (scale + 1e-8)


def denormalize_pcl(pc, center, scale):
    return pc * scale + center

def chamfer_distance(gen, ref):
    """
    gen, ref: (B, N, 3)
    Returns squared bidirectional Chamfer distance with batch mean reduction.
    """
    dist = ((gen.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(-1)
    dist1 = jt.min(dist, dim=2)
    dist2 = jt.min(dist, dim=1)
    return dist1.mean(dim=1).mean() + dist2.mean(dim=1).mean()

def chamfer_distance_unit_sphere(gen, ref, batch_reduction='mean', point_reduction='mean'):
    """
    gen, ref: (B, N, 3)
    """
    ref, center, scale = normalize_sphere(ref)
    gen = normalize_pcl(gen, center, scale)
    
    dist = ((gen.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(-1)
    
    dist1 = jt.min(dist, dim=2)
    dist2 = jt.min(dist, dim=1)
    
    if point_reduction == 'mean':
        dist1 = dist1.mean(dim=1)
        dist2 = dist2.mean(dim=1)
    elif point_reduction == 'sum':
        dist1 = dist1.sum(dim=1)
        dist2 = dist2.sum(dim=1)
    
    loss = dist1 + dist2
    if batch_reduction == 'mean':
        loss = loss.mean()
    elif batch_reduction == 'sum':
        loss = loss.sum()
    return loss
