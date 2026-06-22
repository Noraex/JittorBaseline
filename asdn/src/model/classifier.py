from typing import Dict, List, Optional

import jittor as jt
import numpy as np

from .pointops_jittor import get_knn_idx
from .spec import ModelSpec
from ..data.asset import Asset


def _entropy_numpy(points: np.ndarray) -> float:
    voxel_size = 0.001 * 100000.0 / max(points.shape[0], 1)
    min_bound = points.min(axis=0)
    idx = np.floor((points - min_bound) / voxel_size).astype(np.int64)
    _, inverse = np.unique(idx, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float32)
    if counts.size == 0:
        return 0.0
    hist, _ = np.histogram(counts, bins=10, range=(0.0, float(counts.max()) + 1e-6))
    hist = hist.astype(np.float32)
    hist[hist == 0] = 1.0
    prob = hist / hist.sum()
    return float(-(prob * np.log(prob + 1e-8)).sum())


def entropy_ratio_target(pc_noisy: jt.Var, pc_clean: jt.Var, rho_clip: Optional[List[float]] = None) -> jt.Var:
    noisy_np = pc_noisy.numpy()
    clean_np = pc_clean.numpy()
    targets = []
    for noisy, clean in zip(noisy_np, clean_np):
        clean_entropy = max(_entropy_numpy(clean), 1e-6)
        noisy_entropy = _entropy_numpy(noisy)
        targets.append(noisy_entropy / clean_entropy)
    targets = np.array(targets, dtype=np.float32)
    if rho_clip is not None:
        targets = np.clip(targets, float(rho_clip[0]), float(rho_clip[1]))
    return jt.array(targets).reshape(-1, 1)


def lambda_from_rho(rho: jt.Var, gamma: float = 0.396, num_layers: int = 4) -> jt.Var:
    rho = jt.maximum(rho, 0.0)
    lam = jt.ceil(num_layers - (num_layers - 1) * jt.log(gamma * rho + 1.0))
    return jt.minimum(jt.maximum(lam, 2.0), float(num_layers))


class EdgeConv(jt.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, aggregation: str = "max"):
        super().__init__()
        if aggregation not in {"max", "mean"}:
            raise ValueError(f"unknown EdgeConv aggregation: {aggregation}")
        self.aggregation = aggregation
        self.mlp = jt.nn.Sequential(
            jt.nn.Linear(2 * in_channels, out_channels),
            jt.nn.BatchNorm1d(out_channels),
            jt.nn.ReLU(),
            jt.nn.Linear(out_channels, out_channels),
            jt.nn.BatchNorm1d(out_channels),
            jt.nn.ReLU(),
        )
        self.skip = jt.nn.Sequential(
            jt.nn.Linear(in_channels, out_channels),
            jt.nn.BatchNorm1d(out_channels),
            jt.nn.ReLU(),
        )

    def execute(self, x: jt.Var, knn_idx: jt.Var) -> jt.Var:
        neighbors = []
        for b in range(x.shape[0]):
            neighbors.append(x[b][knn_idx[b]])
        x_j = jt.stack(neighbors, dim=0)
        x_i = x.unsqueeze(2).broadcast(x_j.shape)
        feat = jt.concat([x_i, x_j - x_i], dim=-1)
        out = self.mlp(feat.reshape(-1, feat.shape[-1]))
        out = out.reshape(x.shape[0], x.shape[1], knn_idx.shape[-1], -1)
        if self.aggregation == "max":
            out = jt.max(out, dim=2)
        else:
            # Match the provided Jittor port: scatter-add messages and divide
            # by neighbor count + 1 before adding the self projection.
            out = out.sum(dim=2) / float(knn_idx.shape[-1] + 1)
        return out + self.skip(x.reshape(-1, x.shape[-1])).reshape(x.shape[0], x.shape[1], -1)


class ASDNClassifierNet(jt.nn.Module):
    def __init__(self, k: int = 32, embedding_dim: int = 256, aggregation: str = "max"):
        super().__init__()
        self.k = k
        self.conv1 = EdgeConv(3, 16, aggregation)
        self.conv2 = EdgeConv(16, 24, aggregation)
        self.conv3 = EdgeConv(24, 72, aggregation)
        self.conv4 = EdgeConv(16 + 24 + 72, embedding_dim, aggregation)
        self.head = jt.nn.Sequential(
            jt.nn.Linear(embedding_dim, 128, bias=False),
            jt.nn.ReLU(),
            jt.nn.Linear(128, 64),
            jt.nn.ReLU(),
            jt.nn.Linear(64, 1),
            jt.nn.Tanh(),
        )

    def execute(self, x: jt.Var) -> jt.Var:
        k = min(self.k + 1, x.shape[1])
        idx = get_knn_idx(x, x, k)[:, :, 1:]
        x1 = self.conv1(x, idx)
        idx = get_knn_idx(x1, x1, min(self.k + 1, x1.shape[1]))[:, :, 1:]
        x2 = self.conv2(x1, idx)
        idx = get_knn_idx(x2, x2, min(self.k + 1, x2.shape[1]))[:, :, 1:]
        x3 = self.conv3(x2, idx)
        x_cat = jt.concat([x1, x2, x3], dim=-1)
        idx = get_knn_idx(x3, x3, min(self.k + 1, x3.shape[1]))[:, :, 1:]
        feat = self.conv4(x_cat, idx)
        feat = jt.mean(feat, dim=1)
        return self.head(feat)


class ASDNClassifierModule(ModelSpec):
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        cfg = self.model_config
        self.rho_clip = cfg.get("rho_clip", None)
        self.net = ASDNClassifierNet(
            k=cfg.get("frame_knn", 32),
            embedding_dim=cfg.get("embedding_dim", 256),
            aggregation=cfg.get("aggregation", "max"),
        )

    def training_step(self, batch: Dict) -> Dict:
        noisy_size = batch["pc_noisy"].shape[-2]
        clean_size = batch["pc_clean"].shape[-2]
        pc_noisy = batch["pc_noisy"].reshape(-1, noisy_size, 3).float32()
        pc_clean = batch["pc_clean"].reshape(-1, clean_size, 3).float32()
        pred = self.net(pc_noisy)
        target = entropy_ratio_target(pc_noisy, pc_clean, self.rho_clip)
        err = jt.abs(pred - target)
        pred_lambda = lambda_from_rho(pred)
        target_lambda = lambda_from_rho(target)
        return {
            "loss": ((pred - target) ** 2).mean(),
            "rho_pred_mean": pred.mean(),
            "rho_pred_min": jt.min(pred),
            "rho_pred_max": jt.max(pred),
            "rho_target_mean": target.mean(),
            "rho_mae": err.mean(),
            "lambda_pred_mean": pred_lambda.mean(),
            "lambda_target_mean": target_lambda.mean(),
        }

    def execute(self, **kwargs) -> Dict:  # type: ignore
        return self.training_step(**kwargs)

    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        processed = []
        for asset in batch:
            assert asset.meta is not None
            processed.append({
                "pc_noisy": asset.meta["pc_noisy"].astype(np.float32),
                "pc_clean": asset.meta["pc_clean"].astype(np.float32),
            })
        return processed
