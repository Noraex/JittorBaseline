from math import ceil
from typing import Dict, List, Optional

import jittor as jt
import numpy as np
from scipy.spatial import cKDTree

from .asdn_blocks import Downsampling, StartBlock, Upsampling
from .classifier import ASDNClassifierNet
from .pointops_jittor import farthest_point_sampling, make_offsets
from .spec import ModelSpec
from ..data.asset import Asset


def chamfer_distance(pred: jt.Var, ref: jt.Var) -> jt.Var:
    dist = ((pred.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(dim=-1)
    dist1 = jt.min(dist, dim=2)
    dist2 = jt.min(dist, dim=1)
    return dist1.mean(dim=1) + dist2.mean(dim=1)


def info_cd_loss(pred: jt.Var, ref: jt.Var) -> jt.Var:
    dist = ((pred.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(dim=-1)
    dist1 = jt.min(dist, dim=2)
    dist2 = jt.min(dist, dim=1)
    d1 = jt.sqrt(jt.maximum(dist1, 1e-9))
    d2 = jt.sqrt(jt.maximum(dist2, 1e-9))
    e1 = jt.exp(-0.5 * d1)
    e2 = jt.exp(-0.5 * d2)
    # Same information-weighted idea as ASDN InfoCD, kept numerically stable.
    info1 = -jt.log(e1 / ((e1.sum(dim=-1, keepdims=True) + 1e-7) ** 1e-7) + 1e-9)
    info2 = -jt.log(e2 / ((e2.sum(dim=-1, keepdims=True) + 1e-7) ** 1e-7) + 1e-9)
    return 0.5 * (info1.mean(dim=1) + info2.mean(dim=1))


def info_cd_original_scale_loss(pred: jt.Var, ref: jt.Var) -> jt.Var:
    dist = ((pred.unsqueeze(2) - ref.unsqueeze(1)) ** 2).sum(dim=-1)
    dist1 = jt.min(dist, dim=2)
    dist2 = jt.min(dist, dim=1)
    d1 = jt.sqrt(jt.maximum(dist1, 1e-9))
    d2 = jt.sqrt(jt.maximum(dist2, 1e-9))
    e1 = jt.exp(-0.5 * d1)
    e2 = jt.exp(-0.5 * d2)
    info1 = -jt.log(e1 / ((e1.sum(dim=-1, keepdims=True) + 1e-7) ** 1e-7) + 1e-9)
    info2 = -jt.log(e2 / ((e2.sum(dim=-1, keepdims=True) + 1e-7) ** 1e-7) + 1e-9)
    return (info1.sum() + info2.sum()) / (2.0 * pred.shape[0])


class ASDNFeatureExtraction(jt.nn.Module):
    def __init__(
        self,
        d_in: int = 0,
        d_out: int = 32,
        n_cls: int = 3,
        nsample: int = 16,
        stride_list: Optional[List[int]] = None,
    ):
        super().__init__()
        if stride_list is None:
            stride_list = [4, 3, 2, 1]
        self.num_down_blocks = len(stride_list)
        stride_dim_list = [1.5, 1.5, 1.5, 1.5]
        d_prev = d_in
        self.encoder_blocks = jt.nn.ModuleList()
        self.decoder_blocks = jt.nn.ModuleList()
        self.encoder_skip_dims: List[int] = []

        self.encoder_blocks.append(StartBlock(d_prev, d_out))
        d_prev = d_out
        for stride_idx, stride in enumerate(stride_list):
            self.encoder_skip_dims.append(d_prev)
            next_dim = int(d_prev * stride_dim_list[stride_idx])
            self.encoder_blocks.append(Downsampling(d_prev, next_dim, nsample, stride))
            d_prev = next_dim

        skip_dims = list(reversed(self.encoder_skip_dims))
        for skip_dim in skip_dims:
            self.decoder_blocks.append(Upsampling([d_prev, skip_dim], skip_dim, nsample))
            d_prev = skip_dim

        self.head = jt.nn.Sequential(
            jt.nn.Linear(d_prev, 128, bias=False),
            jt.nn.ReLU(),
            jt.nn.Linear(128, 64),
            jt.nn.ReLU(),
            jt.nn.Linear(64, n_cls),
            jt.nn.Tanh(),
        )

    def execute_depth(self, p: jt.Var, depth: int) -> jt.Var:
        batch_size, num_points, _ = p.shape
        depth = max(1, min(int(depth), self.num_down_blocks))
        x = jt.zeros((batch_size * num_points, 0))
        p_flat = p.reshape(-1, 3)
        o = make_offsets(batch_size, num_points)
        p_stack = []
        x_stack = []
        o_stack = []
        p_cur = p_flat
        x_cur = x
        o_cur = o
        for block in self.encoder_blocks[:depth + 1]:
            p_cur, x_cur, o_cur = block(p_cur, x_cur, o_cur)
            p_stack.append(p_cur)
            x_stack.append(x_cur)
            o_stack.append(o_cur)

        # Last encoder output is the bottleneck; skip it for decoder skip pairs.
        p_cur = p_stack.pop()
        x_cur = x_stack.pop()
        o_cur = o_stack.pop()
        for block in self.decoder_blocks[self.num_down_blocks - depth:]:
            p_dense = p_stack.pop()
            x_dense = x_stack.pop()
            o_dense = o_stack.pop()
            p_cur, x_cur, o_cur = block(p_dense, x_dense, o_dense, p_cur, x_cur, o_cur)

        disp = self.head(x_cur).reshape(batch_size, num_points, -1)
        return disp

    def execute(self, p: jt.Var) -> jt.Var:
        return self.execute_depth(p, self.num_down_blocks)


class ASDNModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.patch_size = cfg.get("patch_size", 1000)
        self.predict_patch_size = cfg.get("predict_patch_size", 1000)
        self.predict_seed_k = cfg.get("predict_seed_k", 5)
        self.predict_seed_k_alpha = cfg.get("predict_seed_k_alpha", 10)
        self.predict_num_steps = cfg.get("predict_num_steps", 1)
        self.predict_step_scale = cfg.get("predict_step_scale", 1.0)
        self.predict_fixed_depth = cfg.get("predict_fixed_depth", None)
        self.predict_merge_mode = cfg.get("predict_merge_mode", "nearest")
        self.predict_merge_sigma = cfg.get("predict_merge_sigma", 1.0)
        self.loss_type = cfg.get("loss_type", "info_cd")
        self.loss_weight_disp = cfg.get("loss_weight_disp", 0.0)
        self.use_adaptive_classifier = cfg.get("use_adaptive_classifier", False)
        self.classifier_ckpt = cfg.get("classifier_ckpt", None)
        self.rho_clip_for_depth = cfg.get("rho_clip_for_depth", [0.0, 1.0])
        self.net = ASDNFeatureExtraction(
            d_in=cfg.get("d_in", 0),
            d_out=cfg.get("d_out", 32),
            n_cls=3,
            nsample=cfg.get("nsample", 16),
            stride_list=cfg.get("stride_list", [4, 3, 2, 1]),
        )
        self.classifier = None
        if self.use_adaptive_classifier:
            self.classifier = ASDNClassifierNet(
                k=cfg.get("classifier_frame_knn", 32),
                embedding_dim=cfg.get("classifier_embedding_dim", 256),
                aggregation=cfg.get("classifier_aggregation", "max"),
            )
            if self.classifier_ckpt:
                state = jt.load(self.classifier_ckpt)
                if isinstance(state, dict) and any(k.startswith("net.") for k in state.keys()):
                    state = {
                        k[len("net."):]: v
                        for k, v in state.items()
                        if k.startswith("net.")
                    }
                self.classifier.load_state_dict(state)

    def _adaptive_depths(self, pc_noisy: jt.Var) -> List[int]:
        if self.classifier is None:
            return [self.net.num_down_blocks for _ in range(pc_noisy.shape[0])]
        with jt.no_grad():
            self.classifier.eval()
            rho = self.classifier(pc_noisy).numpy().reshape(-1)
        gamma = 0.396
        depths = []
        for value in rho:
            if self.rho_clip_for_depth is not None:
                value = float(np.clip(value, float(self.rho_clip_for_depth[0]), float(self.rho_clip_for_depth[1])))
            depth = int(np.ceil(self.net.num_down_blocks - (self.net.num_down_blocks - 1) * np.log(gamma * value + 1.0)))
            depths.append(max(1, min(self.net.num_down_blocks, depth)))
        return depths

    def _predict_disp(self, pc_noisy: jt.Var) -> jt.Var:
        if self.predict_fixed_depth is not None:
            return self.net.execute_depth(pc_noisy, int(self.predict_fixed_depth))
        if not self.use_adaptive_classifier:
            return self.net(pc_noisy)
        disps = []
        for sample, depth in zip(pc_noisy, self._adaptive_depths(pc_noisy)):
            disps.append(self.net.execute_depth(sample.unsqueeze(0), depth))
        return jt.concat(disps, dim=0)

    def load(self, path: str):
        state = jt.load(path)
        if isinstance(state, dict):
            # The ASDN checkpoint may contain classifier.* keys from adaptive
            # runs. Keep prediction-time classifier choices explicit.
            state = {
                k: v
                for k, v in state.items()
                if not k.startswith("classifier.")
            }
        return self.load_state_dict(state)

    def get_supervised_loss(self, pc_noisy: jt.Var, pc_clean: jt.Var) -> jt.Var:
        pred_disp = self._predict_disp(pc_noisy)
        pred = pc_noisy + pred_disp
        if self.loss_type == "info_cd":
            loss = info_cd_loss(pred, pc_clean).mean()
        elif self.loss_type == "info_cd_original":
            loss = info_cd_original_scale_loss(pred, pc_clean).mean()
        elif self.loss_type == "chamfer":
            loss = chamfer_distance(pred, pc_clean).mean()
        else:
            raise ValueError(f"unknown ASDN loss_type: {self.loss_type}")
        if self.loss_weight_disp > 0:
            target = pc_clean - pc_noisy
            loss = loss + self.loss_weight_disp * ((pred_disp - target) ** 2).sum(dim=-1).mean()
        return loss

    def denoise_langevin_dynamics(self, pcl_noisy: jt.Var):
        with jt.no_grad():
            disp = self._predict_disp(pcl_noisy)
            return pcl_noisy + self.predict_step_scale * disp, None

    def training_step(self, batch: Dict) -> Dict:
        noisy_size = batch["pc_noisy"].shape[-2]
        clean_size = batch["pc_clean"].shape[-2]
        pc_noisy = batch["pc_noisy"].reshape(-1, noisy_size, 3).float32()
        pc_clean = batch["pc_clean"].reshape(-1, clean_size, 3).float32()
        return {"loss": self.get_supervised_loss(pc_noisy, pc_clean)}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        outputs = []
        pc_noisy_batch = batch["pc_noisy"]
        for pc_noisy in pc_noisy_batch:
            pc_next = pc_noisy.float32()
            for _ in range(self.predict_num_steps):
                pc_next = patch_based_denoise(
                    self,
                    pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                    merge_mode=self.predict_merge_mode,
                    merge_sigma=self.predict_merge_sigma,
                )
            outputs.append({"pc_denoised": pc_next.numpy().astype(np.float32)})
        return outputs

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        processed = []
        for asset in batch:
            if not self.is_predict():
                assert asset.meta is not None
                processed.append({
                    "pc_noisy": asset.meta["pc_noisy"].astype(np.float32),
                    "pc_clean": asset.meta["pc_clean"].astype(np.float32),
                })
            else:
                assert asset.sampled_vertices_noisy is not None
                processed.append({
                    "pc_noisy": asset.sampled_vertices_noisy.astype(np.float32),
                })
        return processed


def _fps_indices_numpy(points: np.ndarray, num_points: int) -> np.ndarray:
    sampled, idx = farthest_point_sampling(jt.array(points[None, ...]).float32(), num_points)
    return idx.numpy()[0].astype(np.int64)


def patch_based_denoise(
    model: ASDNModule,
    pcl_noisy: jt.Var,
    patch_size: int = 1000,
    seed_k: int = 5,
    seed_k_alpha: int = 10,
    merge_mode: str = "nearest",
    merge_sigma: float = 1.0,
) -> jt.Var:
    points = pcl_noisy.numpy().astype(np.float32)
    n_points = points.shape[0]
    num_patches = max(1, int(seed_k * n_points / patch_size))
    seed_idx = _fps_indices_numpy(points, num_patches)
    seed_points = points[seed_idx]
    tree = cKDTree(points)
    dists, nn_idx = tree.query(seed_points, k=min(patch_size, n_points))
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
        dists = dists[:, None]
    if nn_idx.shape[1] < patch_size:
        pad_count = patch_size - nn_idx.shape[1]
        nn_idx = np.concatenate([nn_idx, np.repeat(nn_idx[:, -1:], pad_count, axis=1)], axis=1)
        dists = np.concatenate([dists, np.repeat(dists[:, -1:], pad_count, axis=1)], axis=1)

    patches = points[nn_idx] - seed_points[:, None, :]
    norm_dists = dists / (dists[:, -1:] + 1e-8)
    all_dists = np.full((num_patches, n_points), np.inf, dtype=np.float32)
    for patch_id in range(num_patches):
        all_dists[patch_id, nn_idx[patch_id]] = norm_dists[patch_id]
    best_patch = np.argmax(np.exp(-all_dists), axis=0)

    denoised_patches = []
    patch_step = max(1, int(ceil(n_points / (seed_k_alpha * patch_size))))
    for start in range(0, num_patches, patch_step):
        curr = jt.array(patches[start:start + patch_step]).float32()
        denoised, _ = model.denoise_langevin_dynamics(curr)
        denoised_patches.append(denoised.numpy())
    denoised_patches = np.concatenate(denoised_patches, axis=0) + seed_points[:, None, :]

    if merge_mode == "nearest":
        out = points.copy()
        for patch_id in range(num_patches):
            assigned = np.where(best_patch == patch_id)[0]
            if assigned.size == 0:
                continue
            local = {int(global_idx): local_idx for local_idx, global_idx in enumerate(nn_idx[patch_id])}
            for global_idx in assigned:
                local_idx = local.get(int(global_idx))
                if local_idx is not None:
                    out[global_idx] = denoised_patches[patch_id, local_idx]
    elif merge_mode == "weighted":
        sigma = max(float(merge_sigma), 1e-6)
        out_sum = np.zeros_like(points, dtype=np.float32)
        weight_sum = np.zeros((n_points, 1), dtype=np.float32)
        for patch_id in range(num_patches):
            patch_idx = nn_idx[patch_id].astype(np.int64)
            patch_dist = norm_dists[patch_id].astype(np.float32)
            weights = np.exp(-patch_dist / sigma).astype(np.float32)[:, None]
            np.add.at(out_sum, patch_idx, denoised_patches[patch_id].astype(np.float32) * weights)
            np.add.at(weight_sum, patch_idx, weights)
        covered = weight_sum[:, 0] > 0
        out = points.copy()
        out[covered] = out_sum[covered] / weight_sum[covered]
    else:
        raise ValueError(f"unknown ASDN predict_merge_mode: {merge_mode}")
    return jt.array(out.astype(np.float32))
