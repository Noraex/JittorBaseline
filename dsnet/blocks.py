from typing import Sequence, Tuple

import jittor as jt
from jittor import nn
import numpy as np


def softmax(x: jt.Var, dim: int) -> jt.Var:
    x = x - jt.max(x, dim=dim, keepdims=True)
    exp_x = jt.exp(x)
    return exp_x / (exp_x.sum(dim=dim, keepdims=True) + 1e-8)


def knn_indices(query: jt.Var, support: jt.Var, k: int) -> jt.Var:
    k = max(1, min(int(k), int(support.shape[1])))
    if query.shape[-1] == 3 and support.shape[-1] == 3:
        _, idx = jt.misc.knn(query, support, k)
        return idx
    dist = ((query.unsqueeze(2) - support.unsqueeze(1)) ** 2).sum(dim=-1)
    _, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    return idx


def batch_gather(values: jt.Var, indices: jt.Var) -> jt.Var:
    gathered = [values[b][indices[b]] for b in range(values.shape[0])]
    return jt.stack(gathered, dim=0)


def fps_indices(points: jt.Var, count: int) -> jt.Var:
    """CPU FPS indices; sampling is non-differentiable by construction."""
    points_np = points.detach().numpy()
    all_indices = []
    for xyz in points_np:
        n = xyz.shape[0]
        m = max(1, min(int(count), n))
        selected = np.empty((m,), dtype=np.int32)
        distance = np.full((n,), np.inf, dtype=np.float64)
        farthest = 0
        for i in range(m):
            selected[i] = farthest
            delta = xyz - xyz[farthest]
            distance = np.minimum(distance, np.sum(delta * delta, axis=1))
            farthest = int(np.argmax(distance))
        all_indices.append(selected)
    return jt.array(np.stack(all_indices)).int32()


class PointMLP(nn.Module):
    def __init__(self, dims: Sequence[int], final_activation: bool = True):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or final_activation:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def execute(self, x: jt.Var) -> jt.Var:
        shape = x.shape
        y = self.net(x.reshape(-1, shape[-1]))
        return y.reshape(*shape[:-1], y.shape[-1])


class EdgeConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int):
        super().__init__()
        self.k = k
        self.mlp = PointMLP((2 * in_dim, out_dim, out_dim))

    def execute(self, xyz: jt.Var, features: jt.Var) -> jt.Var:
        idx = knn_indices(features, features, self.k)
        neighbors = batch_gather(features, idx)
        center = features.unsqueeze(2).broadcast(neighbors.shape)
        edge = jt.concat([center, neighbors - center], dim=-1)
        return jt.max(self.mlp(edge), dim=2)


class NoiseDiscriminator(nn.Module):
    """DGCNN discriminator from Sec. 3.3 of the paper."""
    def __init__(self, k: int = 20, width: int = 64):
        super().__init__()
        self.edge1 = EdgeConv(3, width, k)
        self.edge2 = EdgeConv(width, width, k)
        self.edge3 = EdgeConv(width, 2 * width, k)
        self.point_fuse = PointMLP((4 * width, 2 * width, 2 * width))
        self.head = PointMLP((4 * width, width, 1), final_activation=False)

    def execute(self, xyz: jt.Var) -> jt.Var:
        f1 = self.edge1(xyz, xyz)
        f2 = self.edge2(xyz, f1)
        f3 = self.edge3(xyz, f2)
        point = self.point_fuse(jt.concat([f1, f2, f3], dim=-1))
        pooled = jt.concat([point.mean(dim=1), jt.max(point, dim=1)], dim=-1)
        return jt.sigmoid(self.head(pooled)).reshape(-1)


class NeighborhoodAttentionAggregation(nn.Module):
    """Local NAA operator used by the hierarchical encoder."""
    def __init__(self, in_dim: int, out_dim: int, k: int):
        super().__init__()
        self.k = k
        self.value = PointMLP((in_dim + 3, out_dim, out_dim))
        self.score = PointMLP((in_dim + 3, out_dim, 1), final_activation=False)
        self.skip = PointMLP((in_dim, out_dim))

    def execute(self, xyz: jt.Var, features: jt.Var) -> jt.Var:
        idx = knn_indices(xyz, xyz, self.k)
        nei_xyz = batch_gather(xyz, idx)
        nei_feat = batch_gather(features, idx)
        rel = nei_xyz - xyz.unsqueeze(2)
        local = jt.concat([nei_feat, rel], dim=-1)
        weights = softmax(self.score(local), dim=2)
        aggregated = (weights * self.value(local)).sum(dim=2)
        return aggregated + self.skip(features)


def downsample(xyz: jt.Var, features: jt.Var, count: int) -> Tuple[jt.Var, jt.Var]:
    idx = fps_indices(xyz, count)
    return batch_gather(xyz, idx), batch_gather(features, idx)


def interpolate_features(
    sparse_xyz: jt.Var,
    dense_xyz: jt.Var,
    sparse_features: jt.Var,
    k: int = 3,
) -> jt.Var:
    idx = knn_indices(dense_xyz, sparse_xyz, k)
    xyz_neighbors = batch_gather(sparse_xyz, idx)
    feat_neighbors = batch_gather(sparse_features, idx)
    distance = jt.sqrt(((dense_xyz.unsqueeze(2) - xyz_neighbors) ** 2).sum(dim=-1) + 1e-8)
    weight = 1.0 / (distance + 1e-8)
    weight = weight / (weight.sum(dim=2, keepdims=True) + 1e-8)
    return (feat_neighbors * weight.unsqueeze(-1)).sum(dim=2)


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int, k: int, heads: int = 4):
        super().__init__()
        self.k = k
        if dim % heads != 0:
            raise ValueError("attention dimension must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.to_q = PointMLP((dim, dim), final_activation=False)
        self.to_k = PointMLP((dim, dim), final_activation=False)
        self.to_v = PointMLP((dim, dim), final_activation=False)
        self.out = PointMLP((2 * dim, dim, dim))

    def execute(self, xyz: jt.Var, skip: jt.Var, coarse: jt.Var) -> jt.Var:
        idx = knn_indices(xyz, xyz, self.k)
        b, n, _ = skip.shape
        q = self.to_q(skip).reshape(b, n, self.heads, self.head_dim).unsqueeze(2)
        keys = batch_gather(self.to_k(coarse), idx).reshape(
            b, n, idx.shape[-1], self.heads, self.head_dim
        )
        values = batch_gather(self.to_v(coarse), idx).reshape(
            b, n, idx.shape[-1], self.heads, self.head_dim
        )
        score = (q * keys).sum(dim=-1, keepdims=True) / float(self.head_dim) ** 0.5
        attended = (softmax(score, dim=2) * values).sum(dim=2).reshape(b, n, -1)
        return self.out(jt.concat([skip, attended], dim=-1))


class DenoisingUNet(nn.Module):
    """Paper-inspired NAA encoder / cross-attention decoder denoising block."""
    def __init__(
        self,
        width: int = 64,
        k: int = 16,
        attention_heads: int = 4,
        downsample_ratio: int = 4,
        max_displacement: float = 0.05,
    ):
        super().__init__()
        self.downsample_ratio = downsample_ratio
        self.max_displacement = max_displacement
        self.stem = PointMLP((3, width, width))
        self.enc0a = NeighborhoodAttentionAggregation(width, width, k)
        self.enc0b = NeighborhoodAttentionAggregation(width, width, k)
        self.enc1a = NeighborhoodAttentionAggregation(width, 2 * width, k)
        self.enc1b = NeighborhoodAttentionAggregation(2 * width, 2 * width, k)
        self.enc2a = NeighborhoodAttentionAggregation(2 * width, 4 * width, k)
        self.enc2b = NeighborhoodAttentionAggregation(4 * width, 4 * width, k)
        self.proj2 = PointMLP((4 * width, 2 * width))
        self.fuse1 = CrossAttentionFusion(2 * width, k, attention_heads)
        self.proj1 = PointMLP((2 * width, width))
        self.fuse0 = CrossAttentionFusion(width, k, attention_heads)
        self.head = PointMLP((width, width, 3), final_activation=False)

    def execute(self, xyz: jt.Var) -> jt.Var:
        n = int(xyz.shape[1])
        f0 = self.enc0b(xyz, self.enc0a(xyz, self.stem(xyz)))
        xyz1, f0_sub = downsample(xyz, f0, max(8, n // self.downsample_ratio))
        f1 = self.enc1b(xyz1, self.enc1a(xyz1, f0_sub))
        xyz2, f1_sub = downsample(xyz1, f1, max(4, int(xyz1.shape[1]) // self.downsample_ratio))
        f2 = self.enc2b(xyz2, self.enc2a(xyz2, f1_sub))
        up1 = interpolate_features(xyz2, xyz1, self.proj2(f2))
        d1 = self.fuse1(xyz1, f1, up1)
        up0 = interpolate_features(xyz1, xyz, self.proj1(d1))
        d0 = self.fuse0(xyz, f0, up0)
        displacement = jt.tanh(self.head(d0)) * self.max_displacement
        return xyz + displacement
