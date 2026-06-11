from typing import List

import jittor as jt
from jittor import nn

from .pointops_jittor import flatten_fps, interpolation, query_and_group


def _softmax(x: jt.Var, dim: int) -> jt.Var:
    x = x - jt.max(x, dim=dim, keepdims=True)
    exp_x = jt.exp(x)
    return exp_x / (exp_x.sum(dim=dim, keepdims=True) + 1e-8)


class StartBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in + 3, d_out),
            nn.BatchNorm1d(d_out),
            nn.LeakyReLU(0.2),
        )

    def execute(self, p: jt.Var, x: jt.Var, o: jt.Var):
        return p, self.mlp(p), o


class RFE(nn.Module):
    """Relation Feature Extraction block from ASDN."""

    def __init__(self, d_out: int):
        super().__init__()
        self.pos_mlp = nn.Sequential(
            nn.Conv1d(10, 2 * d_out, 1),
            nn.BatchNorm1d(2 * d_out),
            nn.ReLU(),
            nn.Conv1d(2 * d_out, d_out, 1),
        )
        self.score_fc = nn.Linear(d_out * 2, d_out * 2, bias=False)
        self.out_mlp = nn.Sequential(
            nn.Linear(d_out * 2, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )

    def execute(self, p: jt.Var, x: jt.Var) -> jt.Var:
        center = p[:, 0:1, :].broadcast((p.shape[0], p.shape[1], 3))
        dist = jt.sqrt(((center - p) ** 2).sum(dim=2, keepdims=True) + 1e-8)
        pos = jt.concat([center, p, center - p, dist], dim=-1)
        pos_feat = self.pos_mlp(pos.permute(0, 2, 1)).permute(0, 2, 1)
        fused = jt.concat([pos_feat, x], dim=-1)
        scores = _softmax(self.score_fc(fused), dim=1)
        out = (scores * fused).sum(dim=1)
        return self.out_mlp(out)


class MRE(nn.Module):
    """Multi-scale Relation Enhancement block from ASDN."""

    def __init__(self, d_in: int, d_out: int, nsample: int):
        super().__init__()
        self.nsample = nsample
        hidden = d_out // 2
        fused_dim = hidden * 2
        self.mlp0 = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.mlp1 = nn.Sequential(
            nn.Linear(fused_dim, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )
        self.skip = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )
        self.rfe1 = RFE(hidden)
        self.rfe2 = RFE(hidden)

    def execute(self, p: jt.Var, x: jt.Var, o: jt.Var) -> jt.Var:
        x_start = x
        x = self.mlp0(x)
        grouped, _ = query_and_group(self.nsample, p, p, x, o, o, use_xyz=True, return_index=True)
        x = self.rfe1(grouped[:, :, :3], grouped[:, :, 3:])
        x_mid = x
        grouped, _ = query_and_group(self.nsample, p, p, x, o, o, use_xyz=True, return_index=True)
        x = self.rfe2(grouped[:, :, :3], grouped[:, :, 3:])
        x = jt.concat([x_mid, x], dim=1)
        return self.skip(x_start) + self.mlp1(x)


class Downsampling(nn.Module):
    def __init__(self, d_in: int, d_out: int, nsample: int, stride: int):
        super().__init__()
        self.stride = stride
        self.mre = MRE(d_in, d_out, nsample)

    def execute(self, p: jt.Var, x: jt.Var, o: jt.Var):
        x = self.mre(p, x, o)
        return flatten_fps(p, x, o, self.stride)


def _batch_gather(values: jt.Var, indices: jt.Var, dim: int = 1) -> jt.Var:
    gathered = []
    for b in range(values.shape[0]):
        gathered.append(values[b][indices[b]])
    return jt.stack(gathered, dim=0)


class CrossAttentionPointTransformerLayer(nn.Module):
    def __init__(self, dim: int, attn_mlp_hidden_mult: int = 1, num_neighbors: int = 16):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, dim * attn_mlp_hidden_mult),
            nn.BatchNorm1d(dim * attn_mlp_hidden_mult),
            nn.ReLU(),
            nn.Linear(dim * attn_mlp_hidden_mult, dim),
        )

    def execute(self, x_e: jt.Var, x_r: jt.Var, x_d: jt.Var, pos: jt.Var) -> jt.Var:
        q = self.to_q(x_e)
        k = self.to_k(x_r)
        v = self.to_v(x_d)
        bsz, n_points, channels = q.shape
        if self.num_neighbors is not None and self.num_neighbors < n_points:
            dist = ((pos.unsqueeze(2) - pos.unsqueeze(1)) ** 2).sum(dim=-1)
            _, idx = jt.topk(dist, k=self.num_neighbors, dim=-1, largest=False)
            k = _batch_gather(k, idx)
            v = _batch_gather(v, idx)
            x_e_nei = _batch_gather(x_e, idx)
        else:
            k = k.unsqueeze(1).broadcast((bsz, n_points, n_points, channels))
            v = v.unsqueeze(1).broadcast((bsz, n_points, n_points, channels))
            x_e_nei = x_e.unsqueeze(1).broadcast((bsz, n_points, n_points, channels))
        qk_rel = q.unsqueeze(2) - k
        v = v + x_e_nei
        sim = self.attn_mlp((qk_rel + x_e_nei).reshape(-1, channels))
        sim = sim.reshape(bsz, n_points, -1, channels)
        attn = _softmax(sim, dim=2)
        return (attn * v).sum(dim=2)


class Upsampling(nn.Module):
    def __init__(self, d_in_sparse_fusion: List[int], d_out: int, nsample: int):
        super().__init__()
        d_in_sparse, d_in_dense = d_in_sparse_fusion
        self.cross_attn = CrossAttentionPointTransformerLayer(
            dim=d_in_sparse,
            attn_mlp_hidden_mult=1,
            num_neighbors=nsample,
        )
        self.dense_mlp = nn.Sequential(
            nn.Linear(d_in_dense, d_in_sparse),
            nn.BatchNorm1d(d_in_sparse),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_in_sparse + d_in_dense, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
        )

    def execute(self, p_dense: jt.Var, x_dense: jt.Var, o_dense: jt.Var, p_sparse: jt.Var, x_sparse: jt.Var, o_sparse: jt.Var):
        batch_size = o_dense.shape[0]
        num_points = p_dense.shape[0] // batch_size
        x_dense_proj = self.dense_mlp(x_dense)
        x_sparse_interp = interpolation(p_sparse, p_dense, x_sparse, o_sparse, o_dense, k=8)
        x_enhance = self.cross_attn(
            x_dense_proj.reshape(batch_size, num_points, -1),
            x_sparse_interp.reshape(batch_size, num_points, -1),
            x_sparse_interp.reshape(batch_size, num_points, -1),
            p_dense.reshape(batch_size, num_points, -1),
        ).reshape(batch_size * num_points, -1)
        x = self.mlp(jt.concat([x_enhance, x_dense], dim=-1))
        return p_dense, x, o_dense
