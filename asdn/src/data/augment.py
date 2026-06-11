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

    noise_type: str="laplace"

    gaussian_p: float=0.5
    
    @classmethod
    def parse(cls, **kwargs) -> 'AugmentAddNoise':
        cls.check_keys(kwargs)
        return AugmentAddNoise(**kwargs)
    
    def apply(self, asset: Asset, **kwargs):
        pc = asset.sampled_vertices
        assert pc is not None, "sampled_vertices is None, cannot apply AugmentAddNoise"
        noise_std = np.random.uniform(self.noise_std_min, self.noise_std_max)
        if self.noise_type == "gaussian":
            noise = np.random.normal(0, noise_std, size=pc.shape)
        elif self.noise_type == "mixed":
            if np.random.rand() < self.gaussian_p:
                noise = np.random.normal(0, noise_std, size=pc.shape)
            else:
                noise = np.random.laplace(0, noise_std, size=pc.shape)
        elif self.noise_type == "laplace":
            noise = np.random.laplace(0, noise_std, size=pc.shape)
        else:
            raise ValueError(f"Unknown noise_type: {self.noise_type}")
        asset.sampled_vertices_noisy = pc + noise

        noise_l1 = np.random.normal(0, self.noise_std_min, size=pc.shape)
        noise_l2 = np.random.normal(0, self.noise_std_max, size=pc.shape)
        asset.sampled_vertices_noisy_l1 = pc + noise_l1
        asset.sampled_vertices_noisy_l2 = pc + noise_l2
        if asset.meta is None:
            asset.meta = {}
        asset.meta['noise_std'] = noise_std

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
        pc_noisy_l2 = asset.sampled_vertices_noisy_l2
        
        assert pc is not None
        assert pc_noisy is not None
        if pc_noisy_l2 is None:
            pc_noisy_l2 = pc_noisy
        
        N = pc_noisy_l2.shape[0]
        
        seed_idx = np.random.permutation(N)[:self.num_patches]   # (P,)
        seed_points = pc_noisy_l2[seed_idx]                      # (P, 3)
        
        tree = cKDTree(pc_noisy_l2)
        _, nn_idx = tree.query(seed_points, k=self.patch_size)   # (P, M)

        pat_A_l2 = pc_noisy_l2[nn_idx]  # (P, M, 3)
        pat_B = pc[nn_idx]              # (P, M, 3)

        if asset.meta is None:
            asset.meta = {}
        if self.train_cvm_network:
            t = np.random.uniform(1e-8, 1.0, size=(self.num_patches, 1, 1))
            seed_points_t = (
                t * pc[seed_idx][:, None, :] +
                (1 - t) * pc_noisy_l2[seed_idx][:, None, :]
            )
            asset.meta['pc_noisy_l2'] = pat_A_l2
            asset.meta['pc_clean'] = pat_B
            asset.meta['seed_points_t'] = seed_points_t
            asset.meta['original_time_step'] = t.reshape(self.num_patches)
        else:
            t = np.random.uniform(1e-8, 1.0, size=(self.num_patches, self.patch_size, 1))
            pat_t = t * pat_B + (1 - t) * pat_A_l2
            seed_points_t = (
                t[:, 0:1, :] * pc[seed_idx][:, None, :] +
                (1 - t[:, 0:1, :]) * pc_noisy_l2[seed_idx][:, None, :]
            )

            asset.meta['pc_noisy'] = pat_A_l2 - seed_points_t
            asset.meta['pc_clean'] = pat_B - seed_points_t
            asset.meta['pc_mix'] = pat_t - seed_points_t


@dataclass(frozen=True)
class AugmentPatchASDN(Augment):
    patch_size: int

    num_patches: int

    patch_ratio: float = 1.2

    @classmethod
    def parse(cls, **kwargs) -> 'AugmentPatchASDN':
        cls.check_keys(kwargs)
        return AugmentPatchASDN(**kwargs)

    def apply(self, asset: Asset, **kwargs):
        pc_clean = asset.sampled_vertices
        pc_noisy = asset.sampled_vertices_noisy
        assert pc_clean is not None
        assert pc_noisy is not None

        n_points = pc_noisy.shape[0]
        noisy_k = min(self.patch_size, n_points)
        clean_k = min(max(noisy_k, int(round(self.patch_size * self.patch_ratio))), pc_clean.shape[0])

        seed_idx = np.random.permutation(n_points)[:self.num_patches]
        noisy_seeds = pc_noisy[seed_idx]
        clean_seeds = pc_clean[seed_idx]

        noisy_tree = cKDTree(pc_noisy)
        clean_tree = cKDTree(pc_clean)
        _, noisy_idx = noisy_tree.query(noisy_seeds, k=noisy_k)
        _, clean_idx = clean_tree.query(clean_seeds, k=clean_k)

        if noisy_idx.ndim == 1:
            noisy_idx = noisy_idx[None, :]
        if clean_idx.ndim == 1:
            clean_idx = clean_idx[None, :]

        pc_noisy_patch = pc_noisy[noisy_idx]
        pc_clean_patch = pc_clean[clean_idx]
        center = noisy_seeds[:, None, :]

        if asset.meta is None:
            asset.meta = {}
        asset.meta['pc_noisy'] = (pc_noisy_patch - center).astype(np.float32)
        asset.meta['pc_clean'] = (pc_clean_patch - center).astype(np.float32)

def get_augments(*args) -> List[Augment]:
    MAP = {
        "sample": AugmentSample,
        "normalize_pc": AugmentNormalizePC,
        "add_noise": AugmentAddNoise,
        "linear": AugmentLinear,
        "patch": AugmentPatch,
        "patch_asdn": AugmentPatchASDN,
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
