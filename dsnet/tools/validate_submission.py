import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy-root", type=Path, default=Path("../dataset_test_noisy"))
    parser.add_argument("--result-root", type=Path, default=Path("results_dsnet"))
    args = parser.parse_args()
    noisy_files = sorted(args.noisy_root.glob("shapenet/*/*/noisy.npy"))
    if not noisy_files:
        raise SystemExit(f"no noisy.npy files found under {args.noisy_root}")
    failures = []
    for noisy_path in noisy_files:
        relative = noisy_path.relative_to(args.noisy_root)
        pred_path = args.result_root / relative.parent / "denoised.npy"
        if not pred_path.exists():
            failures.append(f"missing: {pred_path}")
            continue
        noisy = np.load(noisy_path, mmap_mode="r")
        pred = np.load(pred_path, mmap_mode="r")
        if pred.shape != noisy.shape or pred.ndim != 2 or pred.shape[1] != 3:
            failures.append(f"shape: {pred_path}: {pred.shape} != {noisy.shape}")
        if pred.dtype != np.float32:
            failures.append(f"dtype: {pred_path}: {pred.dtype} != float32")
        if not np.isfinite(pred).all():
            failures.append(f"non-finite values: {pred_path}")
    if failures:
        print("\n".join(failures[:50]))
        raise SystemExit(f"validation failed with {len(failures)} issue(s)")
    print(f"validated {len(noisy_files)} predictions")


if __name__ == "__main__":
    main()

