#!/usr/bin/env python3
"""
Load ASDN PyTorch Lightning classify.ckpt (ScaleNet) into Jittor ScaleNet.

Usage:
  python tools/import_classify_ckpt.py \\
    --pytorch_ckpt /mnt/data1/yuchuanhao/ASDN/pretrained/classify.ckpt \\
    --out experiments/asdn_classify/imported_scale_net.pkl
"""

import argparse
import os
import re

import jittor as jt


def _torch_load(path):
    from tools.pytorch_ckpt_loader import load_pytorch_checkpoint

    return load_pytorch_checkpoint(path)


def _map_state_dict(scale_net, state, strip_prefixes=()):
    jt_state = scale_net.state_dict()
    mapped = {}
    for pk, pv in state.items():
        key = pk
        for pref in strip_prefixes:
            if key.startswith(pref):
                key = key[len(pref) :]
        if hasattr(pv, "detach"):
            arr = pv.detach().cpu().numpy()
        elif hasattr(pv, "numpy"):
            arr = pv.numpy()
        else:
            arr = pv
        if key in jt_state and tuple(jt_state[key].shape) == tuple(arr.shape):
            mapped[key] = arr
    if mapped:
        scale_net.load_state_dict(mapped)
    return len(mapped)


def load_scale_net_from_pytorch_ckpt(scale_net, pytorch_ckpt: str):
    """Map Lightning Classify -> feature_nets.0 (ScaleNet) weights."""
    ckpt = _torch_load(pytorch_ckpt)
    state = ckpt.get("state_dict", ckpt)
    n = _map_state_dict(scale_net, state, ("feature_nets.0.", "scale_net."))
    if n == 0:
        raise RuntimeError(
            f"No matching keys in {pytorch_ckpt}. Train stage-1 in starter first."
        )
    print(f"Loaded {n} tensors (PyTorch) from {pytorch_ckpt}")
    return scale_net


def load_scale_net_from_checkpoint(scale_net, ckpt_path: str):
    if ckpt_path.endswith(".ckpt"):
        return load_scale_net_from_pytorch_ckpt(scale_net, ckpt_path)
    obj = jt.load(ckpt_path)
    if hasattr(obj, "scale_net"):
        n = _map_state_dict(scale_net, obj.scale_net.state_dict(), ())
        print(f"Loaded {n} tensors from module {ckpt_path}")
        return scale_net
    if isinstance(obj, dict):
        n = _map_state_dict(scale_net, obj, ("scale_net.",))
        if n == 0:
            n = _map_state_dict(scale_net, obj, ())
        print(f"Loaded {n} tensors from dict {ckpt_path}")
        return scale_net
    raise RuntimeError(f"Unsupported checkpoint: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pytorch_ckpt",
        type=str,
        default="/mnt/data1/yuchuanhao/ASDN/pretrained/classify.ckpt",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="experiments/asdn_classify/imported_scale_net.pkl",
    )
    args = parser.parse_args()

    import sys

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root)
    from src.model.scale_net import ScaleNet

    net = ScaleNet()
    load_scale_net_from_pytorch_ckpt(net, args.pytorch_ckpt)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    jt.save(net.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
