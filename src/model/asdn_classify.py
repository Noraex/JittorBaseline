"""Stage 1: train ScaleNet to predict entropy ratio (ASDN Classify)."""

from typing import Dict, List

import jittor as jt
import numpy as np

from .asdn_classify_val import patch_based_shang
from .entropy import get_entropy_B
from .scale_net import ScaleNet
from .spec import ModelSpec


class ASDNClassifyModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.frame_knn = int(cfg.get("frame_knn", 32))
        self.scale_net = ScaleNet(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=int(cfg.get("feat_embedding_dim", 256)),
            output_dim=1,
        )
        self.val_patch_size = int(cfg.get("val_patch_size", 1000))
        self.val_seed_k = int(cfg.get("val_seed_k", 5))
        self.val_seed_k_alpha = int(cfg.get("val_seed_k_alpha", 10))

    def get_supervised_loss(self, pc_noisy, pc_clean):
        """pc_*: (B, N, 3) seed-relative numpy from augment."""
        noisy_np = (
            pc_noisy.numpy()
            if isinstance(pc_noisy, jt.Var)
            else np.asarray(pc_noisy)
        )
        clean_np = (
            pc_clean.numpy()
            if isinstance(pc_clean, jt.Var)
            else np.asarray(pc_clean)
        )
        H_noisy = get_entropy_B(noisy_np)
        H_clean = get_entropy_B(clean_np)
        target_ratio = H_noisy / (H_clean + 1e-8)

        x = pc_noisy if isinstance(pc_noisy, jt.Var) else jt.array(pc_noisy)
        pred, _ = self.scale_net(x)
        target = jt.array(target_ratio.astype(np.float32))
        return ((pred - target) ** 2).mean()

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch["pc_noisy"].shape[-2]
        pc_noisy = batch["pc_noisy"].reshape(-1, patch_size, 3)
        pc_clean = batch["pc_clean"].reshape(-1, patch_size, 3)
        loss = self.get_supervised_loss(pc_noisy, pc_clean)
        return {"loss": loss}

    def execute(self, **kwargs) -> Dict:
        return self.training_step(**kwargs)

    def process_fn(self, batch: List) -> List[Dict]:
        res = []
        for b in batch:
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
        return res

    @jt.no_grad()
    def validation_step(self, batch: Dict) -> Dict:
        """整云 patch_based_shang MAE（对齐 classify.validation_step）."""
        losses = []
        for i in range(batch["pc_noisy"].shape[0]):
            noisy = batch["pc_noisy"][i]
            clean = batch["pc_clean"][i]
            mae, _, _ = patch_based_shang(
                self.scale_net,
                noisy,
                clean,
                patch_size=self.val_patch_size,
                seed_k=self.val_seed_k,
                seed_k_alpha=self.val_seed_k_alpha,
            )
            losses.append(mae)
        return {"loss": jt.stack(losses).mean()}

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        raise NotImplementedError("Stage-1 classify is train-only in this starter.")
