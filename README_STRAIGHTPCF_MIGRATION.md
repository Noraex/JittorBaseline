# StraightPCF PyTorch to Jittor Migration

This starter code now mirrors the official StraightPCF VM architecture in Jittor:

- `src/model/feature.py`: DGCNN-style `FeatureExtraction`, `DynamicEdgeConv`, and `Decoder`.
- `src/model/vm.py`: VM training and denoising logic.
- `src/model/cvm.py`: coupled VM chain matching `StraightPCF/models/cvm.py`.
- `src/model/straightpcf.py`: distance estimator plus coupled VM update loop.
- `tools/check_vm_structure.py`: parameter name and shape comparison.
- `tools/convert_vm_checkpoint.py`: PyTorch VM checkpoint to Jittor checkpoint conversion.
- `tools/test_vm_forward_alignment.py`: single-batch PyTorch/Jittor forward comparison.

## Structure Check

From the repository root:

```bash
python starter_code/tools/check_vm_structure.py \
  --torch-ckpt StraightPCF/pretrained_vm/ckpt_vm.pt \
  --print-state
```

The report prints PyTorch checkpoint tensors, Jittor model tensors, matched keys,
missing keys, shape mismatches, and skipped keys. `num_batches_tracked` is skipped
because it is a PyTorch BatchNorm bookkeeping tensor and is not a migratable
Jittor parameter.

## Convert VM Checkpoint

```bash
python starter_code/tools/convert_vm_checkpoint.py \
  --torch-ckpt StraightPCF/pretrained_vm/ckpt_vm.pt \
  --output starter_code/checkpoints/ckpt_vm_jittor.pkl
```

The converter:

1. loads the official PyTorch checkpoint with PyTorch,
2. extracts `state_dict`,
3. converts tensors to NumPy,
4. assigns matching tensors into the Jittor VM,
5. saves a Jittor checkpoint,
6. reloads it and checks that parameter values were preserved.

It refuses to save if any migratable parameter is missing or shape-mismatched.

## Forward Alignment

```bash
python starter_code/tools/test_vm_forward_alignment.py \
  --torch-ckpt StraightPCF/pretrained_vm/ckpt_vm.pt \
  --batch-size 2 \
  --num-points 64
```

Both models are switched to eval mode. The script prints max and mean absolute
error for one fixed random input batch. Small differences can remain because the
official model uses PyTorch3D/PyG kernels while the Jittor port uses native
Jittor tensor ops for kNN/topk and grouped max aggregation.

## Notes

- VM parameter names are intentionally kept aligned with the official checkpoint,
  for example `encoder.conv1.mlp.0.weight`, `decoder.lin_1.weight`, and
  `decoder.bn_1_out.running_mean`.
- Linear and BatchNorm parameter shapes match PyTorch directly; no transpose is
  applied during conversion. If a future Jittor version exposes a different
  layout, the converter will print a shape mismatch instead of silently loading.
- The official `StraightPCF/` directory is unchanged and used only as reference
  code and checkpoint source.
