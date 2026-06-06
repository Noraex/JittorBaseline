"""ASDN U-Net blocks (pointops + MRE/RFE), Jittor port of ASDN/models/blocks.py."""

import jittor as jt
from jittor import nn

from ..ops import pointops_jt as pointops


def block_decider(name):
    if name == "startblock":
        return StartBlock
    if name == "upsample":
        return Upsampling
    if name == "downsample":
        return Downsampling
    raise ValueError(name)


class StartBlock(nn.Module):
    def __init__(self, d_in, d_out, nsample, stride):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in + 3, d_out),
            nn.BatchNorm1d(d_out),
            nn.LeakyReLU(0.2),
        )

    def execute(self, p, x, o):
        x = self.mlp(p)
        return p, x, o


class RFE(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.BiMLP = nn.Sequential(
            nn.Conv1d(10, 2 * d_out, 1),
            nn.BatchNorm1d(2 * d_out),
            nn.ReLU(),
            nn.Conv1d(2 * d_out, d_out, 1),
        )
        self.score_fn = nn.Sequential(
            nn.Linear(d_out * 2, d_out * 2, bias=False),
        )
        self.mlp_out = nn.Sequential(
            nn.Linear(d_out * 2, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )

    def execute(self, p, x):
        extended_coords = p[:, 0:1, :].broadcast((p.shape[0], 16, 3))
        neighbors = p
        dist = jt.sqrt(((extended_coords - neighbors) ** 2).sum(2, keepdims=True))
        concat = jt.concat(
            [extended_coords, neighbors, extended_coords - neighbors, dist], dim=-1
        )
        p_c = self.BiMLP(concat.permute(0, 2, 1)).permute(0, 2, 1)
        p_x = jt.concat([p_c, x], dim=-1)
        scores = nn.softmax(self.score_fn(p_x), dim=-2)
        features = (scores * p_x).sum(1)
        return self.mlp_out(features)


class MRE(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.mlp0 = nn.Sequential(
            nn.Linear(d_in, d_out // 2),
            nn.BatchNorm1d(d_out // 2),
            nn.ReLU(),
        )
        self.mlp1 = nn.Sequential(
            nn.Linear(d_out, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )
        self.mlp01 = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )
        self.Rfe_1 = RFE(d_out // 2, d_out // 2)
        self.Rfe_2 = RFE(d_out // 2, d_out // 2)

    def execute(self, p, x, o):
        x_start = x
        x = self.mlp0(x)
        xr = pointops.queryandgroup(
            16, p, p, x, None, offset=o, new_offset=o, use_xyz=True, return_index=True
        )[0]
        x = self.Rfe_1(xr[:, :, :3], xr[:, :, 3:])
        x_middle = x
        xr = pointops.queryandgroup(
            16, p, p, x, None, offset=o, new_offset=o, use_xyz=True, return_index=True
        )[0]
        x = self.Rfe_2(xr[:, :, :3], xr[:, :, 3:])
        x = jt.concat([x_middle, x], dim=1)
        return self.mlp01(x_start) + self.mlp1(x)


class Downsampling(nn.Module):
    def __init__(self, d_in, d_out, nsample, stride):
        super().__init__()
        self.stride = stride
        self.mre = MRE(d_in, d_out)

    def execute(self, p, x, o):
        x = self.mre(p, x, o)
        count = int(o[0]) * self.stride // (self.stride + 1)
        n_o = jt.array([count * (i + 1) for i in range(o.shape[0])], dtype="int32")
        idx = pointops.furthestsampling(p, o, n_o)
        n_p = p[idx, :]
        n_x = x[idx, :]
        return n_p, n_x, n_o


def batched_index_select(values, indices, dim=1):
    """values: (B, N, C), indices: (B, N, k) -> (B, N, k, C)"""
    B, N, k = indices.shape
    C = values.shape[-1]
    b = jt.arange(B).reshape(B, 1, 1).broadcast((B, N, k))
    return values[b, indices, :]


class CrossAttentionPointTransformerLayer(nn.Module):
    def __init__(self, dim, attn_mlp_hidden_mult=4, num_neighbors=None):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.attn_bimlp = nn.Sequential(
            nn.Linear(dim, dim * attn_mlp_hidden_mult),
            nn.BatchNorm1d(dim * attn_mlp_hidden_mult),
            nn.ReLU(),
            nn.Linear(dim * attn_mlp_hidden_mult, dim),
        )

    def execute(self, x_e, x_r, x_d, pos):
        n = x_e.shape[1]
        q = self.to_q(x_e)
        k = self.to_k(x_r)
        v = self.to_v(x_d)
        qk_rel = q.unsqueeze(2) - k.unsqueeze(1)
        if self.num_neighbors is not None and self.num_neighbors < n:
            rel_pos = pos.unsqueeze(2) - pos.unsqueeze(1)
            rel_dist = rel_pos.norm(dim=-1)
            _, indices = jt.topk(rel_dist, k=self.num_neighbors, dim=-1, largest=False)
            v = batched_index_select(v, indices, dim=1)
            k = batched_index_select(k, indices, dim=1)
            qk_rel = q.unsqueeze(2) - k
            x_e = batched_index_select(x_e, indices, dim=1)
        v = v + x_e
        B, N, neigh_num, C = qk_rel.shape
        sim = self.attn_bimlp((qk_rel + x_e).reshape(B * N * neigh_num, C)).reshape(
            B, N, neigh_num, C
        )
        attn = nn.softmax(sim, dim=-2)
        agg = (attn * v).sum(2)
        return agg


class Upsampling(nn.Module):
    def __init__(self, d_in_sparse_fusion, d_out, nsample):
        super().__init__()
        d_in_sparse, d_in_dense = d_in_sparse_fusion
        self.CrossPT_func = CrossAttentionPointTransformerLayer(
            dim=d_in_sparse, attn_mlp_hidden_mult=1, num_neighbors=16
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_in_sparse + d_in_dense, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )
        self.dense_mlp = nn.Sequential(
            nn.Linear(d_in_dense, d_in_sparse),
            nn.BatchNorm1d(d_in_sparse),
            nn.ReLU(),
        )

    def execute(self, p1, x1, o1, p2, x2, o2, batch_size=5):
        num_points = p1.shape[0] // batch_size
        x1_dense = self.dense_mlp(x1)
        x2_interpolated = pointops.interpolation(p2, p1, x2, o2, o1, k=8)
        x1_enhance = self.CrossPT_func(
            x1_dense.reshape(batch_size, num_points, -1),
            x2_interpolated.reshape(batch_size, num_points, -1),
            x2_interpolated.reshape(batch_size, num_points, -1),
            p1.reshape(batch_size, num_points, -1),
        ).reshape(batch_size * num_points, -1)
        x = self.mlp(jt.concat([x1_enhance, x1], dim=-1))
        return p1, x, o1
