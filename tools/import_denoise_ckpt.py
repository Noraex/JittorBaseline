#!/usr/bin/env python3
"""
将 ASDN PyTorch Lightning denoisenet-*.ckpt 的 U-Net 权重导入 Jittor FeatureExtractionUNet。

Usage:
  python tools/import_denoise_ckpt.py \\
    --pytorch_ckpt /path/to/denoisenet.ckpt \\
    --out experiments/asdn_denoise/imported_unet.pkl
"""

import argparse
import os
import sys


def _torch_load(path):
    from tools.pytorch_ckpt_loader import load_pytorch_checkpoint

    return load_pytorch_checkpoint(path)


def _map_state_dict(module, state, strip_prefixes=()):
    jt_state = module.state_dict()
    mapped = {}
    for pk, pv in state.items():
        key = pk
        for pref in strip_prefixes:
            if key.startswith(pref):
                key = key[len(pref) :]
        if hasattr(pv, "detach"):
            arr = pv.detach().cpu().numpy()
        else:
            arr = pv
        if key in jt_state and tuple(jt_state[key].shape) == tuple(arr.shape):
            mapped[key] = arr
    if mapped:
        module.load_state_dict(mapped)
    return len(mapped)


def load_unet_from_pytorch_ckpt(net, pytorch_ckpt: str):
    ckpt = _torch_load(pytorch_ckpt)
    state = ckpt.get("state_dict", ckpt)
    prefixes = (
        "feature_nets.",
        "feature_net.",
    )
    n = 0
    for pref in prefixes:
        n = max(n, _map_state_dict(net, state, (pref,)))
    if n == 0:
        n = _map_state_dict(net, state, ())
    if n == 0:
        raise RuntimeError(f"No matching U-Net keys in {pytorch_ckpt}")
    print(f"Loaded {n} tensors from {pytorch_ckpt}")
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytorch_ckpt", type=str, required=True)
    parser.add_argument(
        "--out",
        type=str,
        default="experiments/asdn_denoise/imported_unet.pkl",
    )
    parser.add_argument("--classify_ckpt", type=str, default=None)
    args = parser.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root)
    import jittor as jt
    from src.model.asdn_unet import FeatureExtractionUNet

    net = FeatureExtractionUNet(
        classify_ckpt=args.classify_ckpt,
        freeze_classify=True,
    )
    load_unet_from_pytorch_ckpt(net, args.pytorch_ckpt)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    jt.save(net.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
