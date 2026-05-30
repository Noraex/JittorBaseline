from typing import Dict, List, Optional

import jittor as jt
from jittor import nn
import numpy as np

from .spec import ModelSpec
from .vm import VelocityModule
from ..data.asset import Asset


def get_random_indices(n, m):
    assert m < n
    return jt.array(np.random.permutation(n)[:m]).int32()


class CoupledVMArch(ModelSpec):
    """
    Jittor port of StraightPCF/models/cvm.py.
    This module chains several VelocityModule instances and keeps the same
    training and denoising equations as the official PyTorch implementation.
    """

    def __init__(self, model_config, transform_config, velocity_nets: Optional[List[VelocityModule]] = None):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.frame_knn = cfg["frame_knn"]
        self.tot_its = cfg.get("tot_its", 3)
        self.num_train_points = cfg["num_train_points"]
        self.dsm_sigma = cfg["dsm_sigma"]
        self.num_modules = cfg.get("num_modules", 2)

        if velocity_nets is not None:
            self.velocity_nets = nn.ModuleList(velocity_nets)
            self.num_modules = len(velocity_nets)
        else:
            self.velocity_nets = nn.ModuleList([
                VelocityModule(model_config=dict(cfg), transform_config=self.transform_config)
                for _ in range(self.num_modules)
            ])
            init_velocity_ckpt = cfg.get("init_velocity_ckpt")
            if init_velocity_ckpt:
                for i in range(self.num_modules):
                    self.velocity_nets[i].load(init_velocity_ckpt)

    def get_supervised_loss(self, pcl_clean, pcl_noisy_L2, pcl_seeds_t, original_time_step):
        B, N, d = pcl_noisy_L2.shape
        grad_target = pcl_clean - pcl_noisy_L2

        total_dir_loss = 0.0
        total_consistency_loss = 0.0

        curr_step = (original_time_step * self.num_modules) / self.num_modules
        curr_step = curr_step.unsqueeze(1).unsqueeze(2)
        pcl_noisy = curr_step * pcl_clean + (1 - curr_step) * pcl_noisy_L2
        pcl_noisy = pcl_noisy - pcl_seeds_t

        for mod in range(self.num_modules):
            feat = self.velocity_nets[mod].encoder(pcl_noisy)
            F_dim = feat.shape[2]
            pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F_dim)).reshape(B, N, d)
            total_dir_loss += (((pred_dir - grad_target) ** 2)).sum(dim=-1).mean()

            step = (1.0 - original_time_step.unsqueeze(1).unsqueeze(2)) / self.num_modules
            pcl_noisy = pcl_noisy + step * pred_dir

            if mod < self.num_modules - 1:
                curr_step_plus_1 = (
                    original_time_step * (self.num_modules - (mod + 1)) + (mod + 1)
                ) / self.num_modules
                curr_step_plus_1 = curr_step_plus_1.unsqueeze(1).unsqueeze(2)
                pcl_noisy_interpolated = curr_step_plus_1 * pcl_clean + (1 - curr_step_plus_1) * pcl_noisy_L2
                pcl_noisy_interpolated = pcl_noisy_interpolated - pcl_seeds_t
                total_consistency_loss += (((pcl_noisy_interpolated - pcl_noisy) ** 2)).sum(dim=-1).mean()

        return (total_dir_loss + 10 * total_consistency_loss) / self.dsm_sigma

    @jt.no_grad()
    def denoise_langevin_dynamics(self, pcl_noisy):
        B, N, d = pcl_noisy.shape
        pcl_next = pcl_noisy.clone()
        self.eval()
        for _ in range(self.tot_its):
            for mod in range(self.num_modules):
                feat = self.velocity_nets[mod].encoder(pcl_next)
                F_dim = feat.shape[2]
                pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F_dim)).reshape(B, N, d)
                pcl_next = pcl_next + (1.0 / self.tot_its) * (1.0 / self.num_modules) * pred_dir
        return pcl_next, None

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch["pc_noisy_L2"].shape[-2]
        pc_noisy_L2 = batch["pc_noisy_L2"].reshape(-1, patch_size, 3)
        pc_clean = batch["pc_clean"].reshape(-1, patch_size, 3)
        seed_points_t = batch["seed_points_t"].reshape(-1, 1, 3)
        original_time_step = batch["original_time_step"].reshape(-1)

        loss = self.get_supervised_loss(
            pcl_clean=pc_clean,
            pcl_noisy_L2=pc_noisy_L2,
            pcl_seeds_t=seed_points_t,
            original_time_step=original_time_step,
        )
        return {"loss": loss}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            assert b.meta is not None
            res.append({
                "pc_noisy_L2": b.meta["pc_noisy_L2"],
                "pc_clean": b.meta["pc_clean"],
                "seed_points_t": b.meta["seed_points_t"],
                "original_time_step": b.meta["original_time_step"],
            })
        return res
