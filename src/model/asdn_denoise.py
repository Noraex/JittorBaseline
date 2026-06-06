"""Stage 2: ASDN denoise with InfoCD + adaptive-depth backbone + patch inference."""

from typing import Dict, List, Tuple

import jittor as jt
import numpy as np

from .asdn_backbone import DenoiseFeatureNet
from .asdn_metrics import val_chamfer_full_cloud
from .info_cd import calc_info_cd_loss
from .patch_denoise import patch_based_denoise_asdn
from .spec import ModelSpec


def normalize_unit_sphere(pc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """对齐 ASDN NormalizeUnitSphere / augment normalize_pc."""
    p_max = pc.max(axis=0, keepdims=True)
    p_min = pc.min(axis=0, keepdims=True)
    center = (p_max + p_min) / 2.0
    pc_c = pc - center
    scale = float(np.sqrt((pc_c ** 2).sum(axis=1)).max())
    scale = max(scale, 1e-12)
    return (pc_c / scale).astype(np.float32), center.astype(np.float32), scale


def denormalize_unit_sphere(pc: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return (pc * scale + center).astype(np.float32)


class ASDNDenoiseModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.feature_net = DenoiseFeatureNet(
            frame_knn=int(cfg.get("frame_knn", 32)),
            classify_ckpt=cfg.get("classify_ckpt"),
            freeze_classify=bool(cfg.get("freeze_classify", True)),
        )
        self.info_cd_weight = float(cfg.get("info_cd_weight", 1.0))
        self.use_full_patch = bool(cfg.get("use_full_patch", True))
        self.val_chamfer_subsample = int(cfg.get("val_chamfer_subsample", 2048))

        self.predict_num_steps = int(cfg.get("predict_num_steps", 2))
        self.predict_patch_size = int(cfg.get("predict_patch_size", 1000))
        self.predict_seed_k = int(cfg.get("predict_seed_k", 6))
        self.predict_seed_k_alpha = int(cfg.get("predict_seed_k_alpha", 10))

    def denoise_patches(self, patches: jt.Var) -> jt.Var:
        """One ASDN forward step (no multi-step Langevin). patches: (B, M, 3)."""
        disp = self.feature_net(patches)
        return patches + disp

    def get_supervised_loss(self, pc_noisy, pc_clean):
        B, N, _ = pc_noisy.shape
        pred_disp = self.feature_net(pc_noisy)
        pred_pcl = pc_noisy + pred_disp
        return self.info_cd_weight * calc_info_cd_loss(pred_pcl, pc_clean)

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch["pc_noisy"].shape[-2]
        pc_noisy = batch["pc_noisy"].reshape(-1, patch_size, 3)
        pc_clean = batch["pc_clean"].reshape(-1, patch_size, 3)
        loss = self.get_supervised_loss(pc_noisy, pc_clean)
        return {"loss": loss}

    @jt.no_grad()
    def validation_step(self, batch: Dict) -> Dict:
        """整云 patch 去噪 + 单位球 Chamfer（对齐 denoiseCD.validation_step）."""
        cds = []
        for i in range(batch["pc_noisy"].shape[0]):
            noisy = batch["pc_noisy"][i]
            clean = batch["pc_clean"][i]
            denoised = noisy
            for _ in range(self.predict_num_steps):
                denoised = patch_based_denoise_asdn(
                    self,
                    denoised,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                )
            cds.append(val_chamfer_full_cloud(denoised, clean))
        return {"loss": jt.stack(cds).mean()}

    def execute(self, **kwargs) -> Dict:
        return self.training_step(**kwargs)

    def process_fn(self, batch: List) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                if b.meta is not None and "pc_noisy" in b.meta:
                    res.append(
                        {
                            "pc_noisy": b.meta["pc_noisy"],
                            "pc_clean": b.meta["pc_clean"],
                        }
                    )
                else:
                    assert b.sampled_vertices_noisy is not None and b.sampled_vertices is not None
                    res.append(
                        {
                            "pc_noisy": b.sampled_vertices_noisy,
                            "pc_clean": b.sampled_vertices,
                        }
                    )
            else:
                d = {"pc_noisy": b.sampled_vertices_noisy}
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        out = []
        for pc in batch["pc_noisy"]:
            pc_np = pc.numpy() if isinstance(pc, jt.Var) else np.asarray(pc, dtype=np.float32)
            pc_n, center, scale = normalize_unit_sphere(pc_np)
            pc_next = jt.array(pc_n)
            for _ in range(self.predict_num_steps):
                pc_next = patch_based_denoise_asdn(
                    self,
                    pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                )
            denoised = denormalize_unit_sphere(pc_next.detach().numpy(), center, scale)
            out.append({"pc_denoised": denoised})
        return out
