# Stage-2 Refinement From Checkpoints27

This branch keeps the two-stage refinement experiment that improved the public
score from 52.15 to 57.32.

## Idea

1. Train a normal first-stage denoiser and run it on `dataset_test_noisy`.
2. Fine-tune the same architecture from `checkpoints/chekpoints27.pkl` on lower
   synthetic noise (`0.001` to `0.008`) so it learns small residual corrections.
3. Run the refined model on the first-stage outputs instead of the original
   noisy input.

## Train the refinement model

```bash
python run.py --task configs/task/train_refine_checkpoints27.yaml
```

This writes checkpoints under `experiments_refine_checkpoints27/<timestamp>/`.

## Predict with the refinement model

First make sure the first-stage outputs exist as:

```text
results/shapenet/<synset_id>/<model_id>/denoised.npy
```

Then update `load_ckpt` in:

```text
configs/task/predict_refine_checkpoints27.yaml
```

and run:

```bash
python run.py --task configs/task/predict_refine_checkpoints27.yaml
```

The second-stage outputs are written to:

```text
results_refine_checkpoints27/shapenet/<synset_id>/<model_id>/denoised.npy
```

## Notes

- Keep `configs/model/vm.yaml` architecture-compatible with
  `checkpoints/chekpoints27.pkl`.
- The refinement stage should usually use one prediction step. The input has
  already been denoised once, so aggressive multi-step inference can hurt CD.
