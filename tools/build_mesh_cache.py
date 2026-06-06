#!/usr/bin/env python3
"""预采样 mesh 点云，加速 ASDN 训练（对齐 ASDN jittor_competition 缓存）."""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="./dataset_train")
    parser.add_argument("--datalist", type=str, default="./datalist/train.txt")
    parser.add_argument("--cache_dir", type=str, default="./cache_asdn_pointclouds")
    parser.add_argument("--num_samples", type=int, default=32768)
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, root)
    from src.data.mesh_cache import ensure_pointcloud_cache

    lines = [x.strip() for x in open(args.datalist) if x.strip()]
    ensure_pointcloud_cache(
        args.dataset_root,
        lines,
        args.num_samples,
        args.cache_dir,
        split_tag=args.split,
    )
    print("done:", args.cache_dir)


if __name__ == "__main__":
    main()
