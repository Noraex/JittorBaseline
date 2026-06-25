from math import ceil
from typing import Dict, List

import jittor as jt
from jittor import nn
import numpy as np
from scipy.spatial import cKDTree

from src.data.asset import Asset
from src.model.spec import ModelSpec

from .blocks import DenoisingUNet, NoiseDiscriminator, batch_gather, knn_indices
from .routing import decision_index
from .transforms import DSNetTransform


def estimate_normals(points: np.ndarray, k: int) -> np.ndarray:
    n = points.shape[0]
    k = max(3, min(int(k), n))
    _, idx = cKDTree(points).query(points, k=k)
    neighborhoods = points[idx]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / float(k)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    return normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)


def normal_similarity(
    noisy: np.ndarray,
    clean: np.ndarray,
    normal_k: int,
    gamma: float,
) -> float:
    noisy_n = estimate_normals(noisy, normal_k)
    clean_n = estimate_normals(clean, normal_k)
    # PCA normals have arbitrary signs; abs makes the supervision orientable.
    cosine = np.abs(np.sum(noisy_n * clean_n, axis=1))
    theta = np.arccos(np.clip(cosine, 0.0, 1.0))
    return float(np.exp(-(theta ** 4) / max(float(gamma), 1e-8)).mean())


def chamfer_distance(pred: jt.Var, target: jt.Var) -> jt.Var:
    distance = ((pred.unsqueeze(2) - target.unsqueeze(1)) ** 2).sum(dim=-1)
    return jt.min(distance, dim=2).mean() + jt.min(distance, dim=1).mean()


def metric_losses(pred: jt.Var, target: jt.Var, metric_num_points: int) -> Dict[str, jt.Var]:
    """Competition-aligned metric losses on a bounded random point subset."""
    n = pred.shape[-2]
    metric_n = max(1, min(int(metric_num_points), int(n)))
    if metric_n < n:
        metric_idx = jt.array(np.random.permutation(n)[:metric_n]).int32()
        pred = pred[:, metric_idx, :]
        target = target[:, metric_idx, :]
    distance = ((pred.unsqueeze(2) - target.unsqueeze(1)) ** 2).sum(dim=-1)
    pred_to_clean = jt.min(distance, dim=2).mean()
    clean_to_pred = jt.min(distance, dim=1).mean()
    return {
        "final_p2s": pred_to_clean,
        "final_chamfer": pred_to_clean + clean_to_pred,
    }


def displacement_loss(previous: jt.Var, current: jt.Var, target: jt.Var) -> jt.Var:
    idx = knn_indices(previous, target, 1)
    nearest = batch_gather(target, idx).squeeze(2)
    return (((current - previous) - (nearest - previous)) ** 2).sum(dim=-1).mean()


def numpy_fps(points: np.ndarray, count: int) -> np.ndarray:
    count = max(1, min(int(count), len(points)))
    chosen = np.empty((count,), dtype=np.int64)
    distance = np.full((len(points),), np.inf)
    farthest = 0
    for i in range(count):
        chosen[i] = farthest
        delta = points - points[farthest]
        distance = np.minimum(distance, np.sum(delta * delta, axis=1))
        farthest = int(np.argmax(distance))
    return chosen


class DSNet(ModelSpec):
    """Dynamic Skip Net reproduction based on the CVPR manuscript."""
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.training_phase = cfg.get("training_phase", "full")
        self.num_stages = int(cfg.get("num_stages", 4))
        self.min_stage = int(cfg.get("min_stage", 1))
        self.route_beta = float(cfg.get("route_beta", 9.0))
        self.normal_k = int(cfg.get("normal_k", 24))
        self.normal_gamma = float(cfg.get("normal_gamma", 0.1))
        self.stage_target_factors = list(cfg.get("stage_target_factors", [0.25, 0.0625, 0.015625, 0.0]))
        self.dynamic_training = bool(cfg.get("dynamic_training", True))
        self.metric_num_points = int(cfg.get("metric_num_points", 128))
        if len(self.stage_target_factors) != self.num_stages:
            raise ValueError("stage_target_factors must have num_stages entries")

        width = int(cfg.get("width", 64))
        k = int(cfg.get("knn", 16))
        self.discriminator = NoiseDiscriminator(
            k=int(cfg.get("discriminator_knn", 20)),
            width=int(cfg.get("discriminator_width", 64)),
        )
        self.blocks = nn.ModuleList()
        for i in range(self.num_stages):
            self.blocks.append(DenoisingUNet(
                width=width,
                k=k,
                attention_heads=int(cfg.get("attention_heads", 4)),
                downsample_ratio=int(cfg.get("downsample_ratio", 4)),
                max_displacement=float(cfg.get("max_displacement", 0.05)) / float(i + 1),
            ))

        self.predict_patch_size = int(cfg.get("predict_patch_size", 1000))
        self.predict_seed_k = float(cfg.get("predict_seed_k", 4.0))
        self.predict_patch_batch = int(cfg.get("predict_patch_batch", 4))
        self.predict_blend_sharpness = float(cfg.get("predict_blend_sharpness", 4.0))
        self.static_route = bool(cfg.get("static_route", False))

    def get_train_transform(self):
        return DSNetTransform.parse(self.transform_config.get("train_transform"))

    def get_validate_transform(self):
        return DSNetTransform.parse(self.transform_config.get("validate_transform"))

    def get_predict_transform(self):
        return DSNetTransform.parse(self.transform_config.get("predict_transform"))

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        result = []
        for asset in batch:
            if self.is_predict():
                result.append({"pc_noisy": asset.sampled_vertices_noisy})
                continue
            assert asset.meta is not None
            noisy = asset.meta["pc_noisy"].astype(np.float32)
            clean = asset.meta["pc_clean"].astype(np.float32)
            rho = np.asarray([
                normal_similarity(noisy[i], clean[i], self.normal_k, self.normal_gamma)
                for i in range(noisy.shape[0])
            ], dtype=np.float32)
            result.append({"pc_noisy": noisy, "pc_clean": clean, "rho_target": rho})
        return result

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch["pc_noisy"].shape[-2]
        noisy = batch["pc_noisy"].reshape(-1, patch_size, 3)
        clean = batch["pc_clean"].reshape(-1, patch_size, 3)
        rho_target = batch["rho_target"].reshape(-1)
        rho_pred = self.discriminator(noisy)
        rho_loss = ((rho_pred - rho_target) ** 2).mean()
        if self.training_phase == "discriminator":
            return {"rho": rho_loss}

        progressive_cd_total = 0.0
        disp_total = 0.0
        final_chamfer_total = 0.0
        final_p2s_total = 0.0
        base_noise = noisy - clean
        loss_steps = 0
        if self.dynamic_training:
            # Discrete routing is intentionally outside the gradient path. The
            # discriminator is optimized by rho_loss; selected denoisers receive
            # the paper's stage-specific CD/displacement supervision.
            for b in range(noisy.shape[0]):
                current = noisy[b:b + 1]
                stage = decision_index(
                    rho_target[b].item(),
                    self.num_stages,
                    self.min_stage,
                    self.route_beta,
                )
                while stage <= self.num_stages:
                    factor = float(self.stage_target_factors[stage - 1])
                    target = clean[b:b + 1] + factor * base_noise[b:b + 1]
                    refined = self.blocks[stage - 1](current)
                    progressive_cd_total = progressive_cd_total + chamfer_distance(refined, target)
                    disp_total = disp_total + displacement_loss(current, refined, target)
                    loss_steps += 1
                    current = refined
                    if stage == self.num_stages:
                        break
                    proposed = decision_index(
                        self.discriminator(current).item(),
                        self.num_stages,
                        self.min_stage,
                        self.route_beta,
                    )
                    stage = max(stage + 1, proposed)
                metrics = metric_losses(current, clean[b:b + 1], self.metric_num_points)
                final_p2s_total = final_p2s_total + metrics["final_p2s"]
                final_chamfer_total = final_chamfer_total + metrics["final_chamfer"]
            num_final = float(noisy.shape[0])
        else:
            current = noisy
            for stage, factor in enumerate(self.stage_target_factors):
                target = clean + float(factor) * base_noise
                refined = self.blocks[stage](current)
                progressive_cd_total = progressive_cd_total + chamfer_distance(refined, target)
                disp_total = disp_total + displacement_loss(current, refined, target)
                loss_steps += 1
                current = refined
            metrics = metric_losses(current, clean, self.metric_num_points)
            final_p2s_total = metrics["final_p2s"]
            final_chamfer_total = metrics["final_chamfer"]
            num_final = 1.0
        return {
            "progressive_cd": progressive_cd_total / float(loss_steps),
            "disp": disp_total / float(loss_steps),
            "final_chamfer": final_chamfer_total / num_final,
            "final_p2s": final_p2s_total / num_final,
            "rho": rho_loss,
        }

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    def _route_patch(self, patch: jt.Var) -> jt.Var:
        stage = 1 if self.static_route else decision_index(
            self.discriminator(patch).item(),
            self.num_stages,
            self.min_stage,
            self.route_beta,
        )
        current = patch
        while stage <= self.num_stages:
            current = self.blocks[stage - 1](current)
            if stage == self.num_stages:
                break
            if self.static_route:
                stage += 1
            else:
                proposed = decision_index(
                    self.discriminator(current).item(),
                    self.num_stages,
                    self.min_stage,
                    self.route_beta,
                )
                stage = max(stage + 1, proposed)
        return current

    def _denoise_cloud(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        n = points.shape[0]
        patch_size = min(self.predict_patch_size, n)
        num_patches = max(1, int(ceil(self.predict_seed_k * n / patch_size)))
        centers_idx = numpy_fps(points, num_patches)
        centers = points[centers_idx]
        distance, indices = cKDTree(points).query(centers, k=patch_size)
        if patch_size == 1:
            distance = distance[:, None]
            indices = indices[:, None]

        displacement_sum = np.zeros_like(points, dtype=np.float64)
        weight_sum = np.zeros((n, 1), dtype=np.float64)
        for start in range(0, num_patches, self.predict_patch_batch):
            stop = min(num_patches, start + self.predict_patch_batch)
            for patch_id in range(start, stop):
                idx = indices[patch_id]
                patch = points[idx]
                center = centers[patch_id]
                local = patch - center
                # Training and competition clouds are normalized to the unit
                # sphere globally. Keep that scale here; per-patch scaling would
                # shift the discriminator/denoiser distribution at test time.
                local_jt = jt.array(local[None]).float32()
                restored = self._route_patch(local_jt)[0].detach().numpy() + center
                radius = max(float(distance[patch_id, -1]), 1e-8)
                weight = np.exp(-self.predict_blend_sharpness * (distance[patch_id] / radius) ** 2)
                np.add.at(displacement_sum, idx, (restored - patch) * weight[:, None])
                np.add.at(weight_sum[:, 0], idx, weight)
        output = points.copy()
        covered = weight_sum[:, 0] > 0
        output[covered] += (displacement_sum[covered] / weight_sum[covered]).astype(np.float32)
        return output.astype(np.float32)

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        result = []
        for points in batch["pc_noisy"]:
            denoised = self._denoise_cloud(points.detach().numpy())
            if denoised.shape != tuple(points.shape):
                raise RuntimeError("DSNet inference changed the number of points")
            result.append({"pc_denoised": denoised})
        return result
