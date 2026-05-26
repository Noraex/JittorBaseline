from copy import deepcopy
from typing import Dict, List, Optional

import jittor as jt
from jittor import nn
import numpy as np

from .feature import FeatureExtraction, Decoder
from .spec import ModelSpec
from .vm import VelocityModule, patch_based_denoise
from ..data.asset import Asset


def _random_indices(n: int, m: int):
    assert m < n
    return jt.array(np.random.permutation(n)[:m]).int32()


def _load_if_present(module: nn.Module, checkpoint_path: Optional[str]) -> None:
    if checkpoint_path:
        module.load(checkpoint_path)


class CoupledVMArch(ModelSpec):
    """
    Jittor port of StraightPCF's CoupledVMArch.

    It starts from multiple VelocityModule copies and trains them as a straight,
    piecewise-consistent flow from the L2 noisy sample toward the clean sample.
    """

    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config

        self.frame_knn = cfg.get('frame_knn', 32)
        self.tot_its = cfg.get('tot_its', 3)
        self.num_train_points = cfg.get('num_train_points', 128)
        self.dsm_sigma = cfg.get('dsm_sigma', 0.01)
        self.num_modules = cfg.get('num_modules', 4)
        self.predict_num_steps = cfg.get('predict_num_steps', 1)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_seed_k = cfg.get('predict_seed_k', 6)
        self.predict_seed_k_alpha = cfg.get('predict_seed_k_alpha', 1)

        vm_cfg = {
            'frame_knn': self.frame_knn,
            'num_train_points': self.num_train_points,
            'feat_embedding_dim': cfg.get('feat_embedding_dim', 256),
            'decoder_hidden_dim': cfg.get('decoder_hidden_dim', 64),
            'dsm_sigma': self.dsm_sigma,
        }

        self.velocity_nets = []
        velocity_ckpt = cfg.get('velocity_ckpt')
        for i in range(self.num_modules):
            net = VelocityModule(model_config=deepcopy(vm_cfg), transform_config=transform_config)
            _load_if_present(net, velocity_ckpt)
            setattr(self, f'velocity_net_{i}', net)
            self.velocity_nets.append(net)

    def get_supervised_loss(self, pc_clean, pc_noisy_l2, seed_points_t, original_time_step):
        B, N, d = pc_noisy_l2.shape
        pnt_idx = _random_indices(N, self.num_train_points)

        grad_target = pc_clean - pc_noisy_l2
        curr_step = original_time_step.reshape(B, 1, 1)
        pc_noisy = curr_step * pc_clean + (1 - curr_step) * pc_noisy_l2
        pc_noisy = pc_noisy - seed_points_t

        total_dir_loss = 0.0
        total_consistency_loss = 0.0
        for mod in range(self.num_modules):
            feat = self.velocity_nets[mod].encoder(pc_noisy)
            F_dim = feat.shape[2]
            pred_dir = self.velocity_nets[mod].decoder(
                c=feat.reshape(-1, F_dim)
            ).reshape(B, N, d)

            dir_loss = (((pred_dir[:, pnt_idx, :] - grad_target[:, pnt_idx, :]) ** 2.0).sum(dim=-1)).mean()
            total_dir_loss = total_dir_loss + dir_loss

            pc_noisy = pc_noisy + ((1.0 - curr_step) / self.num_modules) * pred_dir

            if mod < self.num_modules - 1:
                next_step = (
                    original_time_step * (self.num_modules - (mod + 1)) + (mod + 1)
                ) / self.num_modules
                next_step = next_step.reshape(B, 1, 1)
                pc_interp = next_step * pc_clean + (1 - next_step) * pc_noisy_l2
                pc_interp = pc_interp - seed_points_t
                consistency_loss = (((pc_interp[:, pnt_idx, :] - pc_noisy[:, pnt_idx, :]) ** 2.0).sum(dim=-1)).mean()
                total_consistency_loss = total_consistency_loss + consistency_loss

        return (total_dir_loss + 10.0 * total_consistency_loss) / self.dsm_sigma

    def denoise_langevin_dynamics(self, pcl_noisy):
        B, N, d = pcl_noisy.shape
        with jt.no_grad():
            pcl_next = pcl_noisy.clone()
            for _ in range(self.tot_its):
                for mod in range(self.num_modules):
                    feat = self.velocity_nets[mod].encoder(pcl_next)
                    F_dim = feat.shape[2]
                    pred_dir = self.velocity_nets[mod].decoder(
                        c=feat.reshape(-1, F_dim)
                    ).reshape(B, N, d)
                    pcl_next = pcl_next + (1.0 / self.tot_its) * (1.0 / self.num_modules) * pred_dir
        return pcl_next, None

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch['pc_clean'].shape[-2]
        pc_clean = batch['pc_clean'].reshape(-1, patch_size, 3)
        pc_noisy_l2 = batch['pc_noisy_l2'].reshape(-1, patch_size, 3)
        seed_points_t = batch['seed_points_t'].reshape(-1, 1, 3)
        original_time_step = batch['original_time_step'].reshape(-1)
        loss = self.get_supervised_loss(
            pc_clean=pc_clean,
            pc_noisy_l2=pc_noisy_l2,
            seed_points_t=seed_points_t,
            original_time_step=original_time_step,
        )
        return {'loss': loss}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch['pc_noisy']
        res = []
        for pc_noisy in pc_noisy_batch:
            pc_next = pc_noisy
            for _ in range(self.predict_num_steps):
                pc_next = patch_based_denoise(
                    model=self,
                    pcl_noisy=pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                )
            res.append({'pc_denoised': pc_next.detach().numpy()})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    'pc_noisy_l2': b.meta['pc_noisy_l2'],
                    'pc_clean': b.meta['pc_clean'],
                    'seed_points_t': b.meta['seed_points_t'],
                    'original_time_step': b.meta['original_time_step'],
                })
            else:
                res.append({'pc_noisy': b.sampled_vertices_noisy})
        return res


class StraightPCF(ModelSpec):
    """
    Jittor port of the final StraightPCF stage.

    The initialized velocity stack predicts directions while the added
    distance head predicts how far along the straight trajectory to move.
    """

    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config

        self.frame_knn = cfg.get('frame_knn', 32)
        self.tot_its = cfg.get('tot_its', 2)
        self.num_train_points = cfg.get('num_train_points', 128)
        self.dsm_sigma = cfg.get('dsm_sigma', 0.01)
        self.num_modules = cfg.get('num_modules', 4)
        self.finetune_loss_weight = cfg.get('finetune_loss_weight', 200.0)
        self.predict_num_steps = cfg.get('predict_num_steps', 1)
        self.predict_patch_size = cfg.get('predict_patch_size', 1000)
        self.predict_seed_k = cfg.get('predict_seed_k', 6)
        self.predict_seed_k_alpha = cfg.get('predict_seed_k_alpha', 1)

        vm_cfg = {
            'frame_knn': self.frame_knn,
            'num_train_points': self.num_train_points,
            'feat_embedding_dim': cfg.get('velocity_feat_embedding_dim', 256),
            'decoder_hidden_dim': cfg.get('velocity_decoder_hidden_dim', 64),
            'dsm_sigma': self.dsm_sigma,
        }
        self.velocity_nets = []
        velocity_ckpt = cfg.get('velocity_ckpt')
        for i in range(self.num_modules):
            net = VelocityModule(model_config=deepcopy(vm_cfg), transform_config=transform_config)
            _load_if_present(net, velocity_ckpt)
            setattr(self, f'velocity_net_{i}', net)
            self.velocity_nets.append(net)

        cvm_ckpt = cfg.get('cvm_ckpt')
        if cvm_ckpt:
            # Loads matching velocity_net_* parameters when the checkpoint was
            # saved from CoupledVMArch. Extra StraightPCF head params are kept.
            try:
                self.load(cvm_ckpt)
            except Exception as e:
                print(f"WARNING: could not initialize velocity stack from {cvm_ckpt}: {e}")

        self.encoder = FeatureExtraction(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=cfg.get('feat_embedding_dim', 128),
            distance_estimation=cfg.get('distance_estimation', True),
        )
        self.decoder = Decoder(
            z_dim=self.encoder.embedding_dim,
            dim=3,
            out_dim=1,
            hidden_size=cfg.get('decoder_hidden_dim', 64),
        )

    def get_supervised_loss(self, pc_clean, pc_noisy_l2, seed_points_t, original_time_step):
        B, N, d = pc_noisy_l2.shape
        pnt_idx = _random_indices(N, self.num_train_points)

        curr_step = original_time_step.reshape(B, 1, 1)
        pc_noisy = curr_step * pc_clean + (1 - curr_step) * pc_noisy_l2

        num = jt.sqrt(((pc_clean - pc_noisy) ** 2.0).sum(dim=-1) + 1e-12)
        den = jt.sqrt(((pc_clean - pc_noisy_l2) ** 2.0).sum(dim=-1) + 1e-12)
        ratio = num[:, 0] / den[:, 0]

        pc_clean = pc_clean - seed_points_t
        pc_noisy = pc_noisy - seed_points_t

        feat_d = self.encoder(pc_noisy)
        F_dim = feat_d.shape[2]
        pred_d = self.decoder(c=feat_d.reshape(-1, F_dim), B=B, N=N).reshape(B)
        distance_loss = ((pred_d - ratio) ** 2.0).mean()

        for mod in range(self.num_modules):
            feat = self.velocity_nets[mod].encoder(pc_noisy)
            F = feat.shape[2]
            pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F)).reshape(B, N, d)
            pc_noisy = pc_noisy + (1.0 / self.num_modules) * pred_d.reshape(B, 1, 1) * pred_dir

        finetune_loss = self.finetune_loss_weight * (((pc_clean[:, pnt_idx, :] - pc_noisy[:, pnt_idx, :]) ** 2.0).sum(dim=-1)).mean()
        return (distance_loss + finetune_loss) / self.dsm_sigma

    def denoise_langevin_dynamics(self, pcl_noisy):
        B, N, d = pcl_noisy.shape
        with jt.no_grad():
            pcl_next = pcl_noisy.clone()
            feat_d = self.encoder(pcl_next)
            F_dim = feat_d.shape[2]
            pred_d = self.decoder(c=feat_d.reshape(-1, F_dim), B=B, N=N).reshape(B, 1, 1)

            for _ in range(self.tot_its):
                for mod in range(self.num_modules):
                    feat = self.velocity_nets[mod].encoder(pcl_next)
                    F = feat.shape[2]
                    pred_dir = self.velocity_nets[mod].decoder(c=feat.reshape(-1, F)).reshape(B, N, d)
                    pcl_next = pcl_next + (1.0 / self.tot_its) * (1.0 / self.num_modules) * pred_d * pred_dir
        return pcl_next, None

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch['pc_clean'].shape[-2]
        pc_clean = batch['pc_clean'].reshape(-1, patch_size, 3)
        pc_noisy_l2 = batch['pc_noisy_l2'].reshape(-1, patch_size, 3)
        seed_points_t = batch['seed_points_t'].reshape(-1, 1, 3)
        original_time_step = batch['original_time_step'].reshape(-1)
        loss = self.get_supervised_loss(
            pc_clean=pc_clean,
            pc_noisy_l2=pc_noisy_l2,
            seed_points_t=seed_points_t,
            original_time_step=original_time_step,
        )
        return {'loss': loss}

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        res = []
        for pc_noisy in batch['pc_noisy']:
            pc_next = pc_noisy
            for _ in range(self.predict_num_steps):
                pc_next = patch_based_denoise(
                    model=self,
                    pcl_noisy=pc_next,
                    patch_size=self.predict_patch_size,
                    seed_k=self.predict_seed_k,
                    seed_k_alpha=self.predict_seed_k_alpha,
                )
            res.append({'pc_denoised': pc_next.detach().numpy()})
        return res

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    'pc_noisy_l2': b.meta['pc_noisy_l2'],
                    'pc_clean': b.meta['pc_clean'],
                    'seed_points_t': b.meta['seed_points_t'],
                    'original_time_step': b.meta['original_time_step'],
                })
            else:
                res.append({'pc_noisy': b.sampled_vertices_noisy})
        return res
