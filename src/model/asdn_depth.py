"""Adaptive depth from noise scale rho (ASDN FeatureExtraction)."""

import math
from typing import List

import jittor as jt

GAMMA = 0.396
L_MAX = 4


def assign_n_layers_from_rho(rho, gamma: float = GAMMA, L: int = L_MAX) -> List[int]:
    """rho: scalar, (B,1) jt.Var, or list of floats -> layer counts in [2, L]."""
    if isinstance(rho, jt.Var):
        vals = [float(x) for x in rho.reshape(-1).numpy().tolist()]
    elif hasattr(rho, "__iter__") and not isinstance(rho, (str, bytes)):
        vals = [float(r) for r in rho]
    else:
        vals = [float(rho)]
    out = []
    for r in vals:
        n = math.ceil(L - (L - 1) * math.log(gamma * r + 1.0))
        out.append(int(max(2, min(L, n))))
    return out
