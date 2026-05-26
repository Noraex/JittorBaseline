# StraightPCF Replica Branch

This branch ports the missing StraightPCF stages from the official PyTorch code
into the Jittor baseline.

## What Was Added

- `CoupledVMArch`, matching `models/cvm.py` from the official repository.
- `StraightPCF`, matching `models/straightpcf.py` with the distance-estimation
  head (`out_dim=1`) and the CVM velocity stack.
- StraightPCF-style patch data fields:
  - `pc_noisy_l2`
  - `seed_points_t`
  - `original_time_step`
- Gaussian L1/L2 noise generation, matching the official `AddNoise` transform.
- Rotation/scale augmentation now applies to sampled point clouds, not only mesh
  vertices.

## Three-Stage Training

Stage 1: train one velocity module.

```bash
python run.py --task configs/task/train_vm_straightpcf.yaml
```

Outputs are saved under `experiments_vm_straightpcf/<timestamp>/`.

Stage 2: set `velocity_ckpt` in `configs/model/cvm.yaml` to the Stage 1
checkpoint, then train the coupled VM stack. The CVM velocity architecture must
match the VM checkpoint exactly, especially `feat_embedding_dim` and
`decoder_hidden_dim`.

```bash
python run.py --task configs/task/train_cvm.yaml
```

Outputs are saved under `experiments_cvm/<timestamp>/`.

Stage 3: set `cvm_ckpt` in `configs/model/straightpcf.yaml` to the Stage 2
checkpoint, then train the final StraightPCF distance head and fine-tuning loss.

```bash
python run.py --task configs/task/train_straightpcf.yaml
```

Outputs are saved under `experiments_straightpcf/<timestamp>/`.

Inference:

```bash
python run.py --task configs/task/predict_straightpcf.yaml
```

Set `load_ckpt` in `configs/task/predict_straightpcf.yaml` to the Stage 3
checkpoint before running prediction.

## Parameters Aligned With The Official Code

- `frame_knn: 32`
- `patch_size: 1000`
- `num_train_points: 128`
- `dsm_sigma: 0.01`
- VM embedding/decoder: `256 / 64`, matching the official training scripts.
- StraightPCF distance head embedding/decoder: `128 / 64`
- CVM modules: `4`
- StraightPCF fine-tune loss weight: `200`
- Inference stitching: `seed_k: 6`, `seed_k_alpha: 1`
