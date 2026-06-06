# ASDN 两阶段方法（Jittor / starter_code）

在 **计图 starter_code** 上实现 ASDN 论文的 **两阶段** 流程，全部使用 **`import jittor as jt`**。

## 两阶段

| 阶段 | PyTorch ASDN | starter_code |
|------|--------------|--------------|
| Stage-1 | `ScaleNet` + 熵比 | `ASDNClassifyModule` |
| Stage-2 | `FeatureExtraction` U-Net + InfoCD | `ASDNDenoiseModule` |

## 已对齐原版的能力

| 模块 | 文件 |
|------|------|
| PairedPatch `patch_ratio=1.2` | `src/data/asdn_patch.py`, `AugmentASDNPatch` |
| 每 shape 每 epoch 1000 patch | `ASDNPatchRepeatDataset` + `trainer.patches_per_shape` |
| Laplace 噪声 | `AugmentLaplaceNoise` |
| Stage-1 验证 `patch_based_shang` | `asdn_classify_val.py` + `validation_step` |
| Stage-2 整云验证 Chamfer | `asdn_metrics.py` + `validation_step` |
| InfoCD（可选 Chamfer3D） | `info_cd.py`；`ASDN_USE_CHAMFER3D=1` |
| ReduceLROnPlateau | `ASDNSystem` |
| Mesh 点云缓存 | `mesh_cache.py`, `tools/build_mesh_cache.py` |
| PyTorch 权重导入 | `import_classify_ckpt.py`, `import_denoise_ckpt.py` |

## 仍无法 1:1 复现的部分

| 项 | 说明 |
|----|------|
| `pointops` CUDA | 使用 `pointops_jt`（Jittor KNN/FPS） |
| Chamfer3D 训练梯度 | 默认 Jittor InfoCD；CUDA 版无反传桥接 |
| PyTorch 去噪 ckpt | 需 `import_denoise_ckpt.py` 或重训 |
| 数据规模 | 比赛 obj 数据，非 ShapeNet 多分辨率列表 |

## 训练

```bash
cd /mnt/data1/yuchuanhao/starter_code

# 可选：预建 mesh 缓存
python tools/build_mesh_cache.py --datalist ./datalist/train.txt --split train
# 然后在 train_asdn_*.yaml 的 trainer 里取消注释 mesh_cache_dir

python run.py --task configs/task/train_asdn_classify.yaml
python run.py --task configs/task/train_asdn_denoise.yaml
```

可选 Chamfer3D InfoCD（仅 forward，训练仍建议 Jittor 版）：

```bash
export ASDN_USE_CHAMFER3D=1
export ASDN_ROOT=/mnt/data1/yuchuanhao/ASDN
```

## 推理

```bash
python run.py --task configs/task/predict_asdn.yaml
```

## 权重导入

```bash
python tools/import_classify_ckpt.py \
  --pytorch_ckpt /mnt/data1/yuchuanhao/ASDN/pretrained/classify.ckpt

python tools/import_denoise_ckpt.py \
  --pytorch_ckpt /path/to/denoisenet.ckpt \
  --classify_ckpt /mnt/data1/yuchuanhao/ASDN/pretrained/classify.ckpt
```

## 超参（与 ASDN 默认一致）

- `patch_size`: 1000  
- `patch_ratio`: 1.2  
- `patches_per_shape_per_epoch`: 1000（`trainer.patches_per_shape`）  
- 训练噪声 Laplace [0.005, 0.02]；验证 0.015  
- 推理：`niters=2`, `seed_k=6`, `seed_k_alpha=10`  
