"""
ASDN FeatureExtraction U-Net (pointops + adaptive depth), Jittor port.
对齐 ASDN/models/feature.py + models/blocks.py
"""

import math
from typing import Optional

import jittor as jt
from jittor import nn

from .asdn_blocks import block_decider
from .scale_net import ScaleNet


class FeatureExtractionUNet(nn.Module):
    def __init__(
        self,
        d_in: int = 0,
        d_out: int = 32,
        n_cls: int = 3,
        nsample: int = 16,
        stride_list=None,
        classify_ckpt: Optional[str] = None,
        freeze_classify: bool = True,
        frame_knn: int = 32,
    ):
        super().__init__()
        if stride_list is None:
            stride_list = [4, 3, 2, 1]
        architecture = [
            "startblock",
            "downsample",
            "downsample",
            "downsample",
            "downsample",
            "upsample",
            "upsample",
            "upsample",
            "upsample",
        ]
        stride_dim_list = [1.5, 1.5, 1.5, 1.5]
        stride_idx = 0
        d_prev = d_in

        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.encoder_skip_dims = []

        for block_name in architecture:
            if "downsample" in block_name:
                self.encoder_skip_dims.append(d_prev)
                stride = stride_list[stride_idx]
                d_out_b = int(d_out * stride_dim_list[stride_idx])
                stride_idx += 1
                self.encoder_blocks.append(
                    block_decider(block_name)(d_prev, d_out_b, nsample, stride)
                )
                d_prev = d_out_b
            elif "upsample" in block_name:
                skip_dim = self.encoder_skip_dims.pop()
                d_out_b = skip_dim
                self.decoder_blocks.append(
                    block_decider(block_name)([d_prev, skip_dim], d_out_b, nsample)
                )
                d_prev = d_out_b
            else:
                self.encoder_blocks.append(
                    block_decider(block_name)(d_prev, d_out, nsample, 1)
                )
                d_prev = d_out

        self.linear0_1 = nn.Linear(d_prev, 128, bias=False)
        self.linear0_2 = nn.Linear(128, 64)
        self.linear0_3 = nn.Linear(64, n_cls)

        self.scale_net = ScaleNet(k=frame_knn, input_dim=3, embedding_dim=256, output_dim=1)
        if classify_ckpt:
            self._load_classify_ckpt(classify_ckpt)
        if freeze_classify:
            for p in self.scale_net.parameters():
                p.stop_grad()

    def _load_classify_ckpt(self, path: str):
        import os
        import sys

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if root not in sys.path:
            sys.path.insert(0, root)
        from tools.import_classify_ckpt import load_scale_net_from_checkpoint

        load_scale_net_from_checkpoint(self.scale_net, path)

    def _assign_n_layer(self, rho_list, gamma=0.396, L=4):
        out = []
        for rho in rho_list:
            r = float(rho)
            n = math.ceil(L - (L - 1) * math.log(gamma * r + 1.0))
            out.append(int(max(2, min(L, n))))
        return out

    def forward_pxo(self, p, x, o):
        """p: (n,3), x: (n,c), o: (B,) cumulative."""
        flag = False
        L = 4
        gamma = 0.396
        batch_size = int((p.shape[0]) // int(o[0]))
        num_points = int(o[0])

        p_b = p.reshape(batch_size, num_points, -1)
        rho, _ = self.scale_net(p_b, None)
        rho_list = [float(r) for r in rho.reshape(-1).numpy().tolist()]
        n_layers = self._assign_n_layer(rho_list)
        layer_2 = [i for i, n in enumerate(n_layers) if n == 2]
        layer_3 = [i for i, n in enumerate(n_layers) if n == 3]
        layer_4 = [i for i, n in enumerate(n_layers) if n == 4]

        p_from_encoder = []
        x_from_encoder = []
        o_from_encoder = []

        for block_i, block in enumerate(self.encoder_blocks):
            if block_i == 3 and layer_2:
                if layer_3 or layer_4:
                    sel = layer_3 + layer_4
                    pts = int(o[0])
                    p = p.reshape(batch_size, pts, -1)[sel, :, :].reshape(-1, 3)
                    x = x.reshape(batch_size, pts, -1)[sel, :, :].reshape(-1, x.shape[-1])
                    o = o[: len(sel)]
                else:
                    flag = True

            if block_i == 4 and layer_3:
                if layer_4:
                    pts = int(o[0])
                    if layer_2:
                        off = len(layer_3) * pts
                        p = p[off:, :]
                        x = x[off:, :]
                        o = o[: len(layer_4)]
                    else:
                        p = p.reshape(batch_size, pts, -1)[layer_4, :, :].reshape(-1, 3)
                        x = x.reshape(batch_size, pts, -1)[layer_4, :, :].reshape(
                            -1, x.shape[-1]
                        )
                        o = o[: len(layer_4)]
                else:
                    flag = True

            if not flag:
                p, x, o = block(p, x, o)
                p_from_encoder.append(p)
                x_from_encoder.append(x)
                o_from_encoder.append(o)
            else:
                lambda_layer = block_i - 1
                break
        else:
            lambda_layer = 4

        x_dense = x_from_encoder.pop()
        p_dense = p_from_encoder.pop()
        o_dense = o_from_encoder.pop()

        dec_blocks = list(self.decoder_blocks[L - lambda_layer :])
        for block_i, block in enumerate(dec_blocks):
            x_dense = x_from_encoder.pop()
            p_dense = p_from_encoder.pop()
            o_dense = o_from_encoder.pop()

            p_dense_corres = p_dense
            x_dense_corres = x_dense
            o_dense_corres = o_dense
            rel_i = block_i - (L - lambda_layer)

            if rel_i == 0 and layer_3:
                if layer_2:
                    off = len(layer_3) * int(o_dense[0])
                    p_dense_corres = p_dense[off:, :]
                    x_dense_corres = x_dense[off:, :]
                    o_dense_corres = o_dense[: len(layer_4)]
                else:
                    p_dense_corres = (
                        p_dense.reshape(batch_size, int(o_dense[0]), -1)[layer_4, :, :]
                        .reshape(-1, 3)
                    )
                    x_dense_corres = (
                        x_dense.reshape(batch_size, int(o_dense[0]), -1)[layer_4, :, :]
                        .reshape(-1, x_dense.shape[-1])
                    )
                    o_dense_corres = o_dense[: len(layer_4)]

            if rel_i == 1 and layer_2:
                sel = layer_3 + layer_4
                p_dense_corres = p_dense.reshape(batch_size, int(o_dense[0]), -1)[
                    sel, :, :
                ].reshape(-1, 3)
                x_dense_corres = x_dense.reshape(batch_size, int(o_dense[0]), -1)[
                    sel, :, :
                ].reshape(-1, x_dense.shape[-1])
                o_dense_corres = o_dense[: len(sel)]

            bs = int(o_dense_corres.shape[0])
            p, x, o = block(
                p_dense_corres,
                x_dense_corres,
                o_dense_corres,
                p,
                x,
                o,
                bs,
            )

            if p.shape[0] != p_dense.shape[0]:
                if rel_i == 0:
                    if layer_2:
                        off = len(layer_3) * int(o_dense[0])
                        p_dense = p_dense.clone()
                        x_dense = x_dense.clone()
                        p_dense[off:, :] = p
                        x_dense[off:, :] = x
                        p, x, o = p_dense, x_dense, o_dense
                    else:
                        p_dense = p_dense.reshape(batch_size, int(o_dense[0]), -1)
                        x_dense = x_dense.reshape(batch_size, int(o_dense[0]), -1)
                        p_dense[layer_4, :, :] = p.reshape(len(layer_4), -1, 3)
                        x_dense[layer_4, :, :] = x.reshape(
                            len(layer_4), -1, x.shape[-1]
                        )
                        p, x, o = p_dense.reshape(-1, 3), x_dense.reshape(-1, x.shape[-1]), o_dense
                if rel_i == 1:
                    sel = layer_3 + layer_4
                    p_dense = p_dense.reshape(batch_size, int(o_dense[0]), -1)
                    x_dense = x_dense.reshape(batch_size, int(o_dense[0]), -1)
                    p_dense[sel, :, :] = p.reshape(len(sel), -1, 3)
                    x_dense[sel, :, :] = x.reshape(len(sel), -1, x.shape[-1])
                    p, x, o = p_dense.reshape(-1, 3), x_dense.reshape(-1, x.shape[-1]), o_dense

        x = nn.relu(self.linear0_1(x))
        x = nn.relu(self.linear0_2(x))
        x_out = jt.tanh(self.linear0_3(x))
        return x_out.reshape(batch_size, num_points, -1)

    def execute(self, pcl: jt.Var) -> jt.Var:
        """pcl: (B, N, 3) -> displacement (B, N, 3)"""
        B, N, _ = pcl.shape
        o = jt.array([(i + 1) * N for i in range(B)], dtype="int32")
        p = pcl.reshape(-1, 3)
        x = jt.zeros((p.shape[0], 0))
        return self.forward_pxo(p, x, o)
