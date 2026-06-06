"""ASDN 验证指标."""

import jittor as jt

from ..ops.chamfer3d_bridge import chamfer_distance_unit_sphere_jt


def normalize_unit_sphere(pc: jt.Var) -> jt.Var:
    c = (pc.max(1, keepdims=True) + pc.min(1, keepdims=True)) / 2
    pc = pc - c
    s = jt.sqrt((pc ** 2).sum(-1, keepdims=True).max(1, keepdims=True))
    return pc / (s + 1e-8)


def val_chamfer_full_cloud(pred: jt.Var, clean: jt.Var) -> jt.Var:
    """pred/clean: (N,3)"""
    return chamfer_distance_unit_sphere_jt(
        pred.unsqueeze(0), clean.unsqueeze(0)
    )
