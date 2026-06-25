from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

from src.data.asset import Asset
from src.data.augment import Augment, get_augments


@dataclass(frozen=True)
class DSNetAdvancedNoise(Augment):
    """Noise augmentation adapted from straightpcf_v2.

    It keeps paired clean/noisy supervision intact, but broadens the training
    distribution with large Gaussian, Laplace, anisotropic noise and optional
    local density holes. Implemented locally so DSNet does not depend on the
    global starter-code AugmentAddNoise signature.
    """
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
    def parse(cls, **kwargs) -> "DSNetAdvancedNoise":
        allowed = {
            "noise_std_min",
            "noise_std_max",
            "gaussian_prob",
            "large_gaussian_prob",
            "laplace_prob",
            "anisotropic_prob",
            "large_noise_std_min",
            "large_noise_std_max",
            "laplace_scale_min",
            "laplace_scale_max",
            "density_variation_p",
            "density_drop_min",
            "density_drop_max",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"unknown DSNetAdvancedNoise keys: {sorted(unknown)}")
        return cls(**kwargs)

    def apply(self, asset: Asset, **kwargs):
        clean = asset.sampled_vertices
        if clean is None:
            raise ValueError("DSNetAdvancedNoise requires sampled_vertices")

        clean = clean.astype(np.float32)
        density_applied = False
        if self.density_variation_p > 0 and np.random.rand() < self.density_variation_p:
            n = clean.shape[0]
            drop_ratio = np.random.uniform(self.density_drop_min, self.density_drop_max)
            drop_count = max(1, min(n - 1, int(n * drop_ratio)))
            center = clean[np.random.randint(n)]
            distance2 = ((clean - center) ** 2).sum(axis=1)
            drop_idx = np.argpartition(distance2, drop_count)[:drop_count]
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[drop_idx] = False
            keep_idx = np.flatnonzero(keep_mask)
            refill_idx = np.random.choice(keep_idx, size=drop_count, replace=True)
            idx = np.concatenate([keep_idx, refill_idx])
            np.random.shuffle(idx)
            clean = clean[idx]
            asset.sampled_vertices = clean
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
        mode = int(np.random.choice(4, p=probs))

        if mode == 0:
            level = float(np.random.uniform(self.noise_std_min, self.noise_std_max))
            noise = np.random.normal(0.0, level, size=clean.shape)
            noise_type = "gaussian"
        elif mode == 1:
            level = float(np.random.uniform(self.large_noise_std_min, self.large_noise_std_max))
            noise = np.random.normal(0.0, level, size=clean.shape)
            noise_type = "large_gaussian"
        elif mode == 2:
            level = float(np.random.uniform(self.laplace_scale_min, self.laplace_scale_max))
            noise = np.random.laplace(0.0, level, size=clean.shape)
            noise_type = "laplace"
        else:
            axis_sigma = np.random.uniform(self.noise_std_min, self.noise_std_max, size=(1, 3))
            level = float(np.sqrt((axis_sigma ** 2).mean()))
            noise = np.random.normal(0.0, 1.0, size=clean.shape) * axis_sigma
            noise_type = "anisotropic"

        noisy = clean + noise.astype(np.float32)
        asset.sampled_vertices = clean.astype(np.float32)
        asset.sampled_vertices_noisy = noisy.astype(np.float32)
        if asset.meta is None:
            asset.meta = {}
        asset.meta["noise_type"] = noise_type
        asset.meta["noise_level"] = np.float32(level)
        asset.meta["density_variation"] = density_applied


@dataclass(frozen=True)
class DSNetPatch(Augment):
    """Patch sampler that uses the actual augmented noise realization.

    The starter-code Patch transform always selects its synthetic max-noise
    cloud. DSNet needs varied residual noise to learn the discriminator, so
    this local transform deliberately patches sampled_vertices_noisy instead.
    """
    patch_size: int
    num_patches: int

    @classmethod
    def parse(cls, **kwargs) -> "DSNetPatch":
        allowed = {"patch_size", "num_patches"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"unknown DSNetPatch keys: {sorted(unknown)}")
        return cls(**kwargs)

    def apply(self, asset: Asset, **kwargs):
        clean = asset.sampled_vertices
        noisy = asset.sampled_vertices_noisy
        if clean is None or noisy is None:
            raise ValueError("DSNetPatch requires clean and noisy sampled point clouds")
        n = noisy.shape[0]
        patch_size = min(int(self.patch_size), n)
        seed_idx = np.random.permutation(n)[: int(self.num_patches)]
        centers = noisy[seed_idx]
        _, neighbor_idx = cKDTree(noisy).query(centers, k=patch_size)
        if patch_size == 1:
            neighbor_idx = neighbor_idx[:, None]
        center = centers[:, None, :]
        if asset.meta is None:
            asset.meta = {}
        asset.meta["pc_noisy"] = (noisy[neighbor_idx] - center).astype(np.float32)
        asset.meta["pc_clean"] = (clean[neighbor_idx] - center).astype(np.float32)


class DSNetTransform:
    def __init__(self, augments: Optional[List[Augment]] = None):
        self.augments = augments or []

    def apply(self, asset: Asset):
        for augment in self.augments:
            augment.apply(asset)

    @classmethod
    def parse(cls, config: Optional[Dict]) -> Optional["DSNetTransform"]:
        if config is None:
            return None
        augments = []
        for raw in config.get("augments", []):
            item = deepcopy(raw)
            target = item.pop("__target__")
            if target == "dsnet_patch":
                augments.append(DSNetPatch.parse(**item))
            elif target == "dsnet_advanced_noise":
                augments.append(DSNetAdvancedNoise.parse(**item))
            else:
                item["__target__"] = target
                augments.extend(get_augments(item))
        return cls(augments)
