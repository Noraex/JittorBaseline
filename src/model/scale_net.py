"""Stage-1 ScaleNet (ASDN models/classifyNet.py) in Jittor."""

from typing import Optional, Tuple

import jittor as jt
from jittor import nn

from .feature import DynamicEdgeConv, get_knn_idx


class ScaleNet(nn.Module):
    def __init__(
        self,
        k: int = 32,
        input_dim: int = 3,
        embedding_dim: int = 256,
        output_dim: int = 1,
    ):
        super().__init__()
        self.k = k
        self.embedding_dim = embedding_dim

        self.conv1 = DynamicEdgeConv(input_dim, 16)
        self.conv2 = DynamicEdgeConv(16, 24)
        self.conv3 = DynamicEdgeConv(24, 72)
        self.conv4 = DynamicEdgeConv(16 + 24 + 72, embedding_dim)

        self.linear1 = nn.Linear(embedding_dim, 128, bias=False)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, output_dim)

    def _edge_index(self, x: jt.Var) -> jt.Var:
        B, N, _ = x.shape
        knn_idx = get_knn_idx(x, x, self.k + 1)[:, :, 1:]
        base = jt.arange(B) * N
        base = base.reshape(B, 1, 1)
        knn_idx = knn_idx + base
        dst = jt.arange(N).reshape(1, N, 1).broadcast((B, N, self.k)) + base
        src = knn_idx.reshape(-1)
        dst = dst.reshape(-1)
        return jt.stack([src, dst], dim=0)

    def execute(
        self, x: jt.Var, disp_feat=None
    ) -> Tuple[jt.Var, Optional[jt.Var]]:
        """x: (B, N, 3) -> rho: (B, 1) after global mean + tanh."""
        B, N, _ = x.shape
        edge = self._edge_index(x)
        flat = x.reshape(B * N, -1)

        x1 = self.conv1(flat, edge).reshape(B, N, -1)
        edge = self._edge_index(x1)
        x1f = x1.reshape(B * N, -1)
        x2 = self.conv2(x1f, edge).reshape(B, N, -1)
        edge = self._edge_index(x2)
        x2f = x2.reshape(B * N, -1)
        x3 = self.conv3(x2f, edge).reshape(B, N, -1)
        edge = self._edge_index(x3)
        comb = jt.concat([x1, x2, x3], dim=-1).reshape(B * N, -1)
        x4 = self.conv4(comb, edge).reshape(B, N, -1)

        x4 = nn.relu(self.linear1(x4))
        x4 = nn.relu(self.linear2(x4))
        x4 = jt.mean(x4, dim=1)
        rho = jt.tanh(self.linear3(x4))
        return rho, None
