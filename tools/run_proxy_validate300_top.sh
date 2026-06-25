#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/pointcloud

mkdir -p /disk/pointcloud
ln -sfn /disk/pointcloud/proxy_val /home/ubuntu/pointcloud/proxy_val
ln -sfn /disk/pointcloud/sweeps /home/ubuntu/pointcloud/sweeps_proxy

python tools/make_proxy_val_split.py \
  --size 300 \
  --seed 2026 \
  --out datalist/proxy_validate.txt

if [ ! -d /disk/pointcloud/proxy_val/noisy ]; then
  python tools/make_fixed_val_set.py \
    --datalist datalist/proxy_validate.txt \
    --mesh_root ./dataset_train \
    --out_root /disk/pointcloud/proxy_val \
    --noise_mix both \
    --seed 2026
fi

CUDA_VISIBLE_DEVICES=6 python tools/sweep_proxy.py \
  --work_dir /disk/pointcloud/sweeps/proxy_validate300_top \
  --proxy_root /disk/pointcloud/proxy_val \
  --datalist datalist/proxy_validate.txt \
  --checkpoints experiments/straightpcf/checkpoint_17.pkl experiments/straightpcf/checkpoint_86.pkl \
  --stage-indices 6 \
  --seed-ks 6 \
  --patch-sizes 1000 \
  --fusion-ks 1 \
  --workers 8 \
  --cuda-device 6 \
  --predict-python-bin /home/miniconda/envs/jittor/bin/python
