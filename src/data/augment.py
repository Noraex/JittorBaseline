from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from scipy.spatial import cKDTree
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .asset import Asset
from .spec import ConfigSpec
from .utils import random_euler_rotation, sample_vertex_groups

@dataclass(frozen=True)
class Augment(ConfigSpec):
    
    @classmethod
    @abstractmethod
    def parse(cls, **kwags) -> 'Augment':
        pass
    
    @abstractmethod
    def apply(self, asset: Asset, **kwargs):
        pass

@dataclass(frozen=True)
class AugmentSample(Augment):
    
    num_samples: int # total number of vertices on the face to be sampled
    
    num_vertex_samples: int=0 # number of vertices to be chosen
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentSample':
        cls.check_keys(kwargs)
        return AugmentSample(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        # Cached clean point clouds bypass OBJ loading/surface sampling while
        # still receiving a fresh permutation (and bootstrap if undersized).
        if asset.sampled_vertices is not None and (asset.vertices is None or asset.faces is None):
            n = asset.sampled_vertices.shape[0]
            replace = n < self.num_samples
            idx = np.random.choice(n, size=self.num_samples, replace=replace)
            asset.sampled_vertices = asset.sampled_vertices[idx]
            return
        assert asset.vertices is not None
        assert asset.faces is not None
        sampled_vertices, sampled_normals, sampled_vertex_groups, hidden_states = sample_vertex_groups(
            vertices=asset.vertices,
            faces=asset.faces,
            num_samples=self.num_samples,
            num_vertex_samples=self.num_vertex_samples,
        )
        asset.sampled_vertices = sampled_vertices

@dataclass(frozen=True)
class AugmentNormalizePC(Augment):
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentNormalizePC':
        cls.check_keys(kwargs)
        return AugmentNormalizePC(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentNormalizePC"
        p_max = pc.max(axis=0)
        p_min = pc.min(axis=0)
        center = (p_max + p_min) / 2
        pc = pc - center
        scale = np.sqrt((pc**2).sum(axis=1).max()).max()
        asset.sampled_vertices = pc / scale

@dataclass(frozen=True)
class AugmentAddNoise(Augment):
    
    noise_std_min: float
    
    noise_std_max: float

    gaussian_prob: float = 1.0
    large_gaussian_prob: float = 0.0
    laplace_prob: float = 0.0
    anisotropic_prob: float = 0.0
    large_noise_std_min: float = 0.020
    large_noise_std_max: float = 0.030
    laplace_scale_min: float = 0.003
    laplace_scale_max: float = 0.015
    density_variation_p: float = 0.0
    density_drop_min: float = 0.05
    density_drop_max: float = 0.20
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentAddNoise':
        cls.check_keys(kwargs)
        return AugmentAddNoise(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentAddNoise"

        # Create a local density hole, then bootstrap retained points to keep N
        # unchanged. Applying the same indices to clean/noisy preserves paired
        # supervision while teaching robustness to non-uniform sampling.
        density_applied = False
        if self.density_variation_p > 0 and np.random.rand() < self.density_variation_p:
            n = pc.shape[0]
            drop_ratio = np.random.uniform(self.density_drop_min, self.density_drop_max)
            drop_count = max(1, min(n - 1, int(n * drop_ratio)))
            center = pc[np.random.randint(n)]
            dist2 = ((pc - center) ** 2).sum(axis=1)
            drop_idx = np.argpartition(dist2, drop_count)[:drop_count]
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[drop_idx] = False
            keep_idx = np.flatnonzero(keep_mask)
            refill_idx = np.random.choice(keep_idx, size=drop_count, replace=True)
            idx = np.concatenate([keep_idx, refill_idx])
            np.random.shuffle(idx)
            pc = pc[idx]
            asset.sampled_vertices = pc
            density_applied = True

        probs = np.asarray([
            self.gaussian_prob,
            self.large_gaussian_prob,
            self.laplace_prob,
            self.anisotropic_prob,
        ], dtype=np.float64)
        if np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError("noise probabilities must be non-negative with a positive sum")
        probs /= probs.sum()
        mode = np.random.choice(4, p=probs)

        if mode == 0:
            level = np.random.uniform(self.noise_std_min, self.noise_std_max)
            noise = np.random.randn(*pc.shape) * level
            noise_type = "gaussian"
        elif mode == 1:
            level = np.random.uniform(self.large_noise_std_min, self.large_noise_std_max)
            noise = np.random.randn(*pc.shape) * level
            noise_type = "large_gaussian"
        elif mode == 2:
            level = np.random.uniform(self.laplace_scale_min, self.laplace_scale_max)
            noise = np.random.laplace(0.0, level, size=pc.shape)
            noise_type = "laplace"
        else:
            # Independent axis scales; RMS is retained as a scalar descriptor.
            axis_sigma = np.random.uniform(self.noise_std_min, self.noise_std_max, size=(1, 3))
            level = float(np.sqrt((axis_sigma ** 2).mean()))
            noise = np.random.randn(*pc.shape) * axis_sigma
            noise_type = "anisotropic"

        asset.sampled_vertices_noisy = (pc + noise).astype(np.float32)
        asset.sampled_vertices = pc.astype(np.float32)
        if asset.meta is None:
            asset.meta = {}
        asset.meta["noise_type"] = noise_type
        asset.meta["noise_level"] = np.float32(level)
        asset.meta["density_variation"] = density_applied

@dataclass(frozen=True)
class AugmentLinear(Augment):
    
    scale: Tuple[float, float]=(1.0, 1.0)
    
    rotate_x_range: Tuple[float, float]=(0.0, 0.0)
    
    rotate_y_range: Tuple[float, float]=(0.0, 0.0)
    
    rotate_z_range: Tuple[float, float]=(0.0, 0.0)
    
    scale_p: float=0.0
    
    rotate_p: float=0.0
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentLinear':
        cls.check_keys(kwargs)
        return AugmentLinear(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        trans_vertex = np.eye(4, dtype=np.float32)
        if np.random.rand() < self.rotate_p:
            r = random_euler_rotation(
                1,
                x_range=self.rotate_x_range,
                y_range=self.rotate_y_range,
                z_range=self.rotate_z_range,
            )[0]
            trans_vertex = r @ trans_vertex
        if np.random.rand() < self.scale_p:
            scale = np.zeros((4, 4), dtype=np.float32)
            scale[0, 0] = np.random.uniform(self.scale[0], self.scale[1])
            scale[1, 1] = np.random.uniform(self.scale[0], self.scale[1])
            scale[2, 2] = np.random.uniform(self.scale[0], self.scale[1])
            scale[3, 3] = 1.0
            trans_vertex = scale @ trans_vertex
        asset.transform(trans_vertex)

@dataclass(frozen=True)
class AugmentPatch(Augment):
    
    patch_size: int
    
    num_patches: int
    
    train_cvm_network: bool
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentPatch':
        cls.check_keys(kwargs)
        return AugmentPatch(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        pc_noisy = asset.sampled_vertices_noisy
        
        assert pc is not None
        assert pc_noisy is not None
        
        N = pc_noisy.shape[0]
        
        seed_idx = np.random.permutation(N)[:self.num_patches]   # (P,)
        seed_points = pc_noisy[seed_idx]                         # (P, 3)
        
        tree = cKDTree(pc_noisy)
        _, nn_idx = tree.query(seed_points, k=self.patch_size)   # (P, M)

        pat_A = pc_noisy[nn_idx]  # (P, M, 3)
        pat_B = pc[nn_idx]        # (P, M, 3)

        if asset.meta is None:
            asset.meta = {}

        l1, l2 = 1e-8, 1.0
        if not self.train_cvm_network:
            t = (l2 - l1) * np.random.rand(self.num_patches, 1, 1) + l1
            t = np.repeat(t, self.patch_size, axis=1)
            pat_t = t * pat_B + (1 - t) * pat_A
            seed_points_t = (
                t[:, 0:1, :] * pc[seed_idx][:, None, :] +
                (1 - t[:, 0:1, :]) * pc_noisy[seed_idx][:, None, :]
            )

            asset.meta['pc_noisy'] = pat_A - seed_points_t
            asset.meta['pc_clean'] = pat_B - seed_points_t
            asset.meta['pc_mix'] = pat_t - seed_points_t
        else:
            original_time_step = ((l2 - l1) * np.random.rand(self.num_patches) + l1).astype(np.float32)
            t = original_time_step[:, None, None]
            seed_points_t = (
                t * pc[seed_idx][:, None, :] +
                (1 - t) * pc_noisy[seed_idx][:, None, :]
            )

            asset.meta['pc_noisy_L2'] = pat_A.astype(np.float32)
            asset.meta['pc_clean'] = pat_B.astype(np.float32)
            asset.meta['seed_points_t'] = seed_points_t.astype(np.float32)
            asset.meta['original_time_step'] = original_time_step.astype(np.float32)

def get_augments(*args) -> List[Augment]:
    MAP = {
        "sample": AugmentSample,
        "normalize_pc": AugmentNormalizePC,
        "add_noise": AugmentAddNoise,
        "linear": AugmentLinear,
        "patch": AugmentPatch,
    }
    MAP: Dict[str, type[Augment]]
    augments = []
    for (i, config) in enumerate(args):
        __target__ = config.get('__target__')
        assert __target__ is not None, f"do not find `__target__` in augment of position {i}"
        c = deepcopy(config)
        del c['__target__']
        augments.append(MAP[__target__].parse(**c))
    return augments
