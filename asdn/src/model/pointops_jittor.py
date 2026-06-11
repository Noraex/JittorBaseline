from typing import List, Tuple

import jittor as jt
import numpy as np


def make_offsets(batch_size: int, num_points: int) -> jt.Var:
    return jt.array([(i + 1) * num_points for i in range(batch_size)]).int32()


def _offset_counts(offset: jt.Var) -> List[int]:
    values = offset.numpy().astype(np.int64).tolist()
    counts = []
    prev = 0
    for value in values:
        counts.append(int(value - prev))
        prev = int(value)
    return counts


def get_knn_idx(query: jt.Var, support: jt.Var, k: int) -> jt.Var:
    """
    query:   (B, M, C)
    support: (B, N, C)
    return:  (B, M, k), indices into support
    """
    if query.shape[-1] == 3 and support.shape[-1] == 3:
        _, idx = jt.misc.knn(query, support, k)
        return idx
    dist = ((query.unsqueeze(2) - support.unsqueeze(1)) ** 2).sum(dim=-1)
    _, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    return idx


def batch_gather(points: jt.Var, idx: jt.Var) -> jt.Var:
    """
    points: (B, N, C)
    idx:    (B, M) or (B, M, K)
    """
    gathered = []
    for b in range(points.shape[0]):
        gathered.append(points[b][idx[b]])
    return jt.stack(gathered, dim=0)


def farthest_point_sampling(pcls: jt.Var, num_points: int) -> Tuple[jt.Var, jt.Var]:
    """
    pcls: (B, N, 3)
    return sampled points and indices. FPS indices are computed on CPU because
    they are non-differentiable and Jittor has no built-in batch FPS op here.
    """
    pcls_np = pcls.numpy()
    batch_sampled = []
    batch_indices = []
    for pts in pcls_np:
        n = pts.shape[0]
        m = max(1, min(int(num_points), n))
        selected = np.empty((m,), dtype=np.int32)
        dist = np.full((n,), 1e10, dtype=np.float64)
        farthest = 0
        for i in range(m):
            selected[i] = farthest
            diff = pts - pts[farthest]
            d = np.sum(diff * diff, axis=1)
            dist = np.minimum(dist, d)
            farthest = int(np.argmax(dist))
        batch_indices.append(selected)
        batch_sampled.append(pts[selected])
    return jt.array(np.stack(batch_sampled, axis=0)).float32(), jt.array(np.stack(batch_indices, axis=0)).int32()


def flatten_fps(p: jt.Var, x: jt.Var, offset: jt.Var, stride: int) -> Tuple[jt.Var, jt.Var, jt.Var]:
    counts = _offset_counts(offset)
    sampled_p = []
    sampled_x = []
    new_offsets = []
    p_start = 0
    total = 0
    for count in counts:
        keep = max(1, int(count * stride // (stride + 1)))
        p_b = p[p_start:p_start + count]
        _, idx = farthest_point_sampling(p_b.unsqueeze(0), keep)
        idx = idx[0]
        sampled_p.append(p_b[idx])
        sampled_x.append(x[p_start:p_start + count][idx])
        total += keep
        new_offsets.append(total)
        p_start += count
    return jt.concat(sampled_p, dim=0), jt.concat(sampled_x, dim=0), jt.array(new_offsets).int32()


def query_and_group(
    nsample: int,
    xyz: jt.Var,
    new_xyz: jt.Var,
    feat: jt.Var,
    offset: jt.Var,
    new_offset: jt.Var,
    use_xyz: bool = True,
    return_index: bool = False,
):
    """
    Flattened batch variant matching ASDN pointops.queryandgroup.
    xyz/new_xyz are flattened point coordinates, feat is flattened features.
    """
    counts = _offset_counts(offset)
    new_counts = _offset_counts(new_offset)
    grouped_all = []
    idx_all = []
    x_start = 0
    nx_start = 0
    for count, new_count in zip(counts, new_counts):
        xyz_b = xyz[x_start:x_start + count].unsqueeze(0)
        new_xyz_b = new_xyz[nx_start:nx_start + new_count].unsqueeze(0)
        feat_b = feat[x_start:x_start + count].unsqueeze(0)
        idx = get_knn_idx(new_xyz_b, xyz_b, min(nsample, count))[0]
        if idx.shape[-1] < nsample:
            pad = idx[:, -1:].broadcast((new_count, nsample - idx.shape[-1]))
            idx = jt.concat([idx, pad], dim=-1)
        grouped_xyz = batch_gather(xyz_b, idx.unsqueeze(0))[0]
        grouped_xyz = grouped_xyz - new_xyz_b[0].unsqueeze(1)
        grouped_feat = batch_gather(feat_b, idx.unsqueeze(0))[0]
        grouped = jt.concat([grouped_xyz, grouped_feat], dim=-1) if use_xyz else grouped_feat
        grouped_all.append(grouped)
        idx_all.append(idx + x_start)
        x_start += count
        nx_start += new_count
    grouped_all = jt.concat(grouped_all, dim=0)
    idx_all = jt.concat(idx_all, dim=0)
    if return_index:
        return grouped_all, idx_all
    return grouped_all


def interpolation(xyz: jt.Var, new_xyz: jt.Var, feat: jt.Var, offset: jt.Var, new_offset: jt.Var, k: int = 8) -> jt.Var:
    """
    Interpolate sparse features at xyz to dense positions new_xyz.
    xyz: sparse coordinates, new_xyz: dense coordinates.
    """
    counts = _offset_counts(offset)
    new_counts = _offset_counts(new_offset)
    out = []
    x_start = 0
    nx_start = 0
    for count, new_count in zip(counts, new_counts):
        xyz_b = xyz[x_start:x_start + count].unsqueeze(0)
        new_xyz_b = new_xyz[nx_start:nx_start + new_count].unsqueeze(0)
        feat_b = feat[x_start:x_start + count].unsqueeze(0)
        kk = min(k, count)
        idx = get_knn_idx(new_xyz_b, xyz_b, kk)[0]
        nn_xyz = batch_gather(xyz_b, idx.unsqueeze(0))[0]
        dist = jt.sqrt(((new_xyz_b[0].unsqueeze(1) - nn_xyz) ** 2).sum(dim=-1) + 1e-8)
        weight = 1.0 / (dist + 1e-8)
        weight = weight / (weight.sum(dim=1, keepdims=True) + 1e-8)
        nn_feat = batch_gather(feat_b, idx.unsqueeze(0))[0]
        out.append((nn_feat * weight.unsqueeze(-1)).sum(dim=1))
        x_start += count
        nx_start += new_count
    return jt.concat(out, dim=0)
