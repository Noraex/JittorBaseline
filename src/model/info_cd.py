"""InfoCD loss (ASDN models/InfoCD.py). 支持 Chamfer3D CUDA 桥接。"""

import os

import jittor as jt

_USE_CHAMFER3D = os.environ.get("ASDN_USE_CHAMFER3D", "0") == "1"


def _min_sq_distances(p1: jt.Var, p2: jt.Var):
    dist = ((p1.unsqueeze(2) - p2.unsqueeze(1)) ** 2).sum(-1)
    return dist.min(2), dist.min(1)


def calc_info_cd_loss_jittor(p1: jt.Var, p2: jt.Var) -> jt.Var:
    dist1, dist2 = _min_sq_distances(p1, p2)
    d1 = jt.sqrt(jt.clamp(dist1, 1e-9, 1e9))
    d2 = jt.sqrt(jt.clamp(dist2, 1e-9, 1e9))
    num1 = jt.exp(-0.5 * d1)
    den1 = jt.sum(num1, dim=-1, keepdims=True) + 1e-7
    distances1 = -jt.log((num1 / den1) ** 1e-7)
    num2 = jt.exp(-0.5 * d2)
    den2 = jt.sum(num2, dim=-1, keepdims=True) + 1e-7
    distances2 = -jt.log((num2 / den2) ** 1e-7)
    return (jt.sum(distances1) + jt.sum(distances2)) / (2.0 * p1.shape[0])


def calc_info_cd_loss(p1: jt.Var, p2: jt.Var) -> jt.Var:
    if _USE_CHAMFER3D:
        from ..ops.chamfer3d_bridge import calc_cd_like_info_v2_torch

        return calc_cd_like_info_v2_torch(p1, p2)
    return calc_info_cd_loss_jittor(p1, p2)
