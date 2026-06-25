from typing import Dict, List, Optional

import jittor as jt
from jittor import nn
import numpy as np

from .feature import Decoder, FeatureExtraction
from .spec import ModelSpec
from .vm import VelocityModule, patch_based_denoise
from ..data.asset import Asset


class StraightPCF(ModelSpec):
    """
    Jittor port of StraightPCF/models/straightpcf.py.
    It keeps the official distance estimator plus coupled VM update loop.
    """

    def __init__(self, model_config, transform_config, velocity_nets: Optional[List[VelocityModule]] = None):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.frame_knn = cfg["frame_knn"]
        self.tot_its = cfg["tot_its"]
        self.num_train_points = cfg["num_train_points"]
        self.dsm_sigma = cfg["dsm_sigma"]
        self.num_modules = cfg.get("num_modules", 2)
        self.predict_patch_size = cfg.get("predict_patch_size", 1000)
        self.predict_seed_k = cfg.get("predict_seed_k", 6)
        self.predict_seed_k_alpha = cfg.get("predict_seed_k_alpha", 1)
        self.predict_fusion_k = cfg.get("predict_fusion_k", 1)
        self.predict_outer_steps = cfg.get("predict_outer_steps", 1)
        self.predict_stage_scales = cfg.get("predict_stage_scales", [1.0])
        self.predict_stage_iterations = cfg.get("predict_stage_iterations", [self.tot_its])
        if len(self.predict_stage_scales) != len(self.predict_stage_iterations):
            raise ValueError("predict_stage_scales and predict_stage_iterations must have the same length")
        self.distance_loss_weight = cfg.get("distance_loss_weight", 1.0)
        self.correspondence_loss_weight = cfg.get("correspondence_loss_weight", 200.0)
        self.chamfer_loss_weight = cfg.get("chamfer_loss_weight", 25.0)
        self.p2s_loss_weight = cfg.get("p2s_loss_weight", 25.0)
        self.metric_num_points = cfg.get("metric_num_points", 128)
        self._inference_step_scale = 1.0
        self._inference_iterations = self.tot_its

        velocity_cfg = dict(cfg)
        velocity_cfg["feat_embedding_dim"] = cfg.get("velocity_feat_embedding_dim", cfg["feat_embedding_dim"])
        velocity_cfg["decoder_hidden_dim"] = cfg.get("velocity_decoder_hidden_dim", cfg["decoder_hidden_dim"])

        if velocity_nets is not None:
            self.velocity_nets = nn.ModuleList(velocity_nets)
            self.num_modules = len(velocity_nets)
        else:
            self.velocity_nets = nn.ModuleList([
                VelocityModule(model_config=dict(velocity_cfg), transform_config=self.transform_config)
                for _ in range(self.num_modules)
            ])
            init_cvm_ckpt = cfg.get("init_cvm_ckpt")
            if init_cvm_ckpt:
                tmp_cvm_cfg = dict(velocity_cfg)
                tmp_cvm_cfg["__target__"] = "CoupledVMArch"
                from .cvm import CoupledVMArch

                cvm = CoupledVMArch(model_config=tmp_cvm_cfg, transform_config=self.transform_config)
                cvm.load(init_cvm_ckpt)
                self.velocity_nets = cvm.velocity_nets
                self.num_modules = len(self.velocity_nets)

        self.encoder = FeatureExtraction(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=cfg["feat_embedding_dim"],
            distance_estimation=cfg.get("distance_estimation", False),
        )
        self.decoder = Decoder(
            z_dim=self.encoder.embedding_dim,
            dim=3,
            out_dim=1,
            hidden_size=cfg["decoder_hidden_dim"],
        )

    def get_supervised_loss(self, pcl_clean, pcl_noisy_L2, pcl_seeds_t, original_time_step):
        B, N, d = pcl_noisy_L2.shape

        curr_step = original_time_step.unsqueeze(1).unsqueeze(2)
        pcl_noisy = curr_step * pcl_clean + (1 - curr_step) * pcl_noisy_L2

        # Since pcl_noisy is the exact linear interpolation, the normalized
        # remaining distance is analytically 1-t. This avoids a fragile 0/0
        # division when a sampled noisy point happens to equal its clean pair.
        ratio = 1.0 - original_time_step

        pcl_clean = pcl_clean - pcl_seeds_t
        pcl_noisy = pcl_noisy - pcl_seeds_t

        feat_d = self.encoder(pcl_noisy)
        F_d = feat_d.shape[2]
        pred_d = self.decoder(c=feat_d.reshape(-1, F_d), B=B, N=N).reshape(B)
        loss = ((pred_d - ratio) ** 2).mean()

        for mod in range(self.num_modules):
            feat = self.velocity_nets[mod].encoder(pcl_noisy)
            F_dim = feat.shape[2]
            pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F_dim)).reshape(B, N, d)
            pcl_noisy = pcl_noisy + (1.0 / self.num_modules) * pred_d.reshape(B, 1, 1) * pred_dir

        correspondence_loss = ((pcl_clean - pcl_noisy) ** 2).sum(dim=-1).mean()

        # Metric-aligned losses are computed on a small random subset. This
        # follows the competition's squared CD/P2S definitions without the
        # memory cost of a full 1000 x 1000 pairwise matrix for every patch.
        metric_n = min(self.metric_num_points, N)
        metric_idx = jt.array(np.random.permutation(N)[:metric_n]).int32()
        pred_metric = pcl_noisy[:, metric_idx, :]
        clean_metric = pcl_clean[:, metric_idx, :]
        pairwise_dist2 = ((pred_metric.unsqueeze(2) - clean_metric.unsqueeze(1)) ** 2).sum(dim=-1)
        pred_to_clean, _ = jt.topk(pairwise_dist2, k=1, dim=2, largest=False)
        clean_to_pred, _ = jt.topk(pairwise_dist2, k=1, dim=1, largest=False)
        p2s_loss = pred_to_clean.mean()
        chamfer_loss = p2s_loss + clean_to_pred.mean()

        total_loss = (
            self.distance_loss_weight * loss
            + self.correspondence_loss_weight * correspondence_loss
            + self.chamfer_loss_weight * chamfer_loss
            + self.p2s_loss_weight * p2s_loss
        )
        return total_loss / self.dsm_sigma

    @jt.no_grad()
    def denoise_langevin_dynamics(self, pcl_noisy):
        B, N, d = pcl_noisy.shape
        pcl_next = pcl_noisy.clone()
        self.eval()

        feat_d = self.encoder(pcl_next)
        F_d = feat_d.shape[2]
        pred_d = self.decoder(c=feat_d.reshape(-1, F_d), B=B, N=N).reshape(B, 1, 1)

        for _ in range(self._inference_iterations):
            for mod in range(self.num_modules):
                feat = self.velocity_nets[mod].encoder(pcl_next)
                F_dim = feat.shape[2]
                pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F_dim)).reshape(B, N, d)
                pred_disp = (
                    self._inference_step_scale
                    * (1.0 / self._inference_iterations)
                    * (1.0 / self.num_modules)
                    * pred_d
                    * pred_dir
                )
                pcl_next = pcl_next + pred_disp

        return pcl_next, None

    def training_step(self, batch: Dict) -> Dict:
        self.velocity_nets.eval()
        self.encoder.train()
        self.decoder.train()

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

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch["pc_noisy"]
        assert pc_noisy_batch.ndim == 3

        res = []
        for pc_noisy in pc_noisy_batch:
            pc_next = pc_noisy
            for stage_scale, stage_iterations in zip(
                self.predict_stage_scales, self.predict_stage_iterations
            ):
                self._inference_step_scale = float(stage_scale)
                self._inference_iterations = int(stage_iterations)
                if self._inference_iterations <= 0:
                    raise ValueError("all predict_stage_iterations values must be positive")
                pc_next = patch_based_denoise(
                    model=self,
                    pcl_noisy=pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                    fusion_k=self.predict_fusion_k,
                )
            self._inference_step_scale = 1.0
            self._inference_iterations = self.tot_its
            res.append({"pc_denoised": pc_next.detach().numpy()})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    "pc_noisy_L2": b.meta["pc_noisy_L2"],
                    "pc_clean": b.meta["pc_clean"],
                    "seed_points_t": b.meta["seed_points_t"],
                    "original_time_step": b.meta["original_time_step"],
                })
            else:
                d = {"pc_noisy": b.sampled_vertices_noisy}
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res
