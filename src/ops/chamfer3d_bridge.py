"""
可选：调用 ASDN 仓库已编译的 PyTorch Chamfer3D（训练需 ASDN 环境 + chamfer_3D）。
不可用时回退到 Jittor info_cd。
"""

import os
from typing import Optional

import jittor as jt

_ASDN_ROOT = os.environ.get("ASDN_ROOT", "/mnt/data1/yuchuanhao/ASDN")
_chamfer_dist = None


def _get_chamfer():
    global _chamfer_dist
    if _chamfer_dist is not None:
        return _chamfer_dist
    import sys

    if _ASDN_ROOT not in sys.path:
        sys.path.insert(0, _ASDN_ROOT)
    try:
        import torch
        from Chamfer3D.dist_chamfer_3D import chamfer_3DDist

        _chamfer_dist = chamfer_3DDist().cuda()
        return _chamfer_dist
    except Exception as e:
        print(f"[chamfer3d_bridge] unavailable: {e}")
        return None


def calc_cd_like_info_v2_torch(p1: jt.Var, p2: jt.Var) -> jt.Var:
    """与 ASDN InfoCD.py 相同公式，底层用 Chamfer3D CUDA。"""
    import torch

    cd = _get_chamfer()
    if cd is None:
        from ..model.info_cd import calc_info_cd_loss_jittor

        return calc_info_cd_loss_jittor(p1, p2)

    t1 = torch.from_numpy(p1.numpy()).float().cuda().contiguous()
    t2 = torch.from_numpy(p2.numpy()).float().cuda().contiguous()
    dist1, dist2, _, _ = cd(t1, t2)
    dist1 = torch.clamp(dist1, min=1e-9)
    dist2 = torch.clamp(dist2, min=1e-9)
    d1 = torch.sqrt(dist1)
    d2 = torch.sqrt(dist2)
    distances1 = -torch.log(
        (torch.exp(-0.5 * d1) / (torch.sum(torch.exp(-0.5 * d1) + 1e-7, dim=-1).unsqueeze(-1)))
        ** 1e-7
    )
    distances2 = -torch.log(
        (torch.exp(-0.5 * d2) / (torch.sum(torch.exp(-0.5 * d2) + 1e-7, dim=-1).unsqueeze(-1)))
        ** 1e-7
    )
    loss = (torch.sum(distances1) + torch.sum(distances2)) / (2 * p1.shape[0])
    return jt.array(loss.detach().cpu().numpy())


def chamfer_distance_unit_sphere_jt(p1: jt.Var, p2: jt.Var) -> jt.Var:
    """验证用单位球 Chamfer（对齐 ASDN models/utils.py）。"""

    def _norm(pc):
        c = (pc.max(1, keepdims=True) + pc.min(1, keepdims=True)) / 2
        pc = pc - c
        s = jt.sqrt((pc ** 2).sum(-1, keepdims=True).max(1, keepdims=True))
        return pc / (s + 1e-8)

    a = _norm(p1)
    b = _norm(p2)
    dist = ((a.unsqueeze(2) - b.unsqueeze(1)) ** 2).sum(-1)
    d1 = dist.min(2)
    d2 = dist.min(1)
    return (d1.mean() + d2.mean()) / 2
