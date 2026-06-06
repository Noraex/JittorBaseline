"""
Jittor 版 pointops（FPS / KNN / group / interpolation），接口对齐 ASDN/pointops/functions/pointops.py。
训练 patch ~1000 点时用分 batch 暴力 KNN；无 CUDA 扩展依赖。
"""

from typing import Optional, Tuple

import jittor as jt


def _batch_ranges(offset: jt.Var):
    o = [0] + [int(x) for x in offset.numpy().tolist()]
    return [(o[i], o[i + 1]) for i in range(len(o) - 1)]


def _fps_indices(pts: jt.Var, m: int) -> jt.Var:
    """Farthest point sampling on single cloud pts: (N, 3) -> (m,) int indices."""
    N = pts.shape[0]
    if m >= N:
        return jt.arange(N)
    dist = jt.ones((N,)) * 1e10
    farthest = 0
    selected = []
    for _ in range(m):
        selected.append(farthest)
        c = pts[farthest]
        d = ((pts - c) ** 2).sum(-1)
        dist = jt.minimum(dist, d)
        fa = jt.argmax(dist, dim=0)
        farthest = int(fa[0].item() if isinstance(fa, tuple) else fa.item())
    return jt.array(selected).int32()


def furthestsampling(p: jt.Var, offset: jt.Var, new_offset: jt.Var) -> jt.Var:
    """p: (n,3), offset/new_offset: cumulative int32 per batch."""
    ranges = _batch_ranges(offset)
    new_ranges = _batch_ranges(new_offset)
    idx_parts = []
    for (s, e), (ns, ne) in zip(ranges, new_ranges):
        m = ne - ns
        if m <= 0:
            continue
        sub = p[s:e]
        local_idx = _fps_indices(sub, m)
        idx_parts.append(local_idx + s)
    return jt.concat(idx_parts, dim=0)


def knnquery(
    nsample: int,
    xyz: jt.Var,
    new_xyz: Optional[jt.Var],
    offset: jt.Var,
    new_offset: jt.Var,
) -> Tuple[jt.Var, jt.Var]:
    if new_xyz is None:
        new_xyz = xyz
    ranges = _batch_ranges(offset)
    new_ranges = _batch_ranges(new_offset)
    idx_list = []
    dist_list = []
    for (s, e), (ns, ne) in zip(ranges, new_ranges):
        src = xyz[s:e]
        qry = new_xyz[ns:ne]
        if qry.shape[0] == 0:
            continue
        dist = ((qry.unsqueeze(1) - src.unsqueeze(0)) ** 2).sum(-1)
        d, idx = jt.topk(dist, k=min(nsample, src.shape[0]), dim=1, largest=False)
        idx_list.append(idx + s)
        dist_list.append(jt.sqrt(d + 1e-8))
    return jt.concat(idx_list, dim=0), jt.concat(dist_list, dim=0)


def queryandgroup(
    nsample: int,
    xyz: jt.Var,
    new_xyz: Optional[jt.Var],
    feat: jt.Var,
    idx: Optional[jt.Var],
    offset: jt.Var,
    new_offset: jt.Var,
    use_xyz: bool = True,
    return_index: bool = False,
):
    if new_xyz is None:
        new_xyz = xyz
    if idx is None:
        idx, _ = knnquery(nsample, xyz, new_xyz, offset, new_offset)
    m, nsample, c = new_xyz.shape[0], idx.shape[1], feat.shape[1]
    idx_flat = idx.reshape(-1).int32()
    grouped_xyz = xyz[idx_flat].reshape(m, nsample, 3)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(1)
    grouped_feat = feat[idx_flat].reshape(m, nsample, c)
    if use_xyz:
        grouped_feat = jt.concat([grouped_xyz, grouped_feat], dim=-1)
    if return_index:
        return grouped_feat, idx
    return grouped_feat


def interpolation(
    xyz: jt.Var,
    new_xyz: jt.Var,
    feat: jt.Var,
    offset: jt.Var,
    new_offset: jt.Var,
    k: int = 3,
) -> jt.Var:
    idx, dist = knnquery(k, xyz, new_xyz, offset, new_offset)
    dist_recip = 1.0 / (dist + 1e-8)
    norm = dist_recip.sum(1, keepdims=True)
    weight = dist_recip / norm
    new_feat = jt.zeros((new_xyz.shape[0], feat.shape[1]))
    for i in range(k):
        new_feat = new_feat + feat[idx[:, i].int32()] * weight[:, i].unsqueeze(-1)
    return new_feat
