import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def smooth_points(points, k=16, iterations=1, alpha=0.25, bilateral_sigma=0.02):
    points = points.astype(np.float64, copy=True)
    original = points.copy()

    for _ in range(iterations):
        tree = cKDTree(points)
        dists, idx = tree.query(points, k=k + 1)
        nn_idx = idx[:, 1:]
        nn_dists = dists[:, 1:]
        neighbors = points[nn_idx]

        if bilateral_sigma and bilateral_sigma > 0:
            weights = np.exp(-(nn_dists ** 2) / (2.0 * bilateral_sigma ** 2))
            weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-12)
            target = (neighbors * weights[..., None]).sum(axis=1)
        else:
            target = neighbors.mean(axis=1)

        points = (1.0 - alpha) * points + alpha * target

    return points.astype(original.dtype, copy=False)


def iter_input_files(input_dir):
    input_dir = Path(input_dir)
    return sorted(input_dir.rglob("denoised.npy"))


def main():
    parser = argparse.ArgumentParser(
        description="Apply conservative kNN smoothing to denoised .npy point clouds."
    )
    parser.add_argument("--input_dir", required=True, help="Directory containing denoised.npy files.")
    parser.add_argument("--output_dir", required=True, help="Directory to write smoothed denoised.npy files.")
    parser.add_argument("--k", type=int, default=16, help="Number of neighbors.")
    parser.add_argument("--iterations", type=int, default=1, help="Smoothing iterations.")
    parser.add_argument("--alpha", type=float, default=0.25, help="Smoothing strength per iteration.")
    parser.add_argument(
        "--bilateral_sigma",
        type=float,
        default=0.02,
        help="Distance sigma for bilateral weights. Use 0 for plain Laplacian smoothing.",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=1.0,
        help="Blend final output with original: output = original*(1-blend) + smoothed*blend.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    files = iter_input_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No denoised.npy files found under {input_dir}")

    for i, src in enumerate(files, 1):
        rel = src.relative_to(input_dir)
        dst = output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        points = np.load(src)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{src} must have shape (N, 3), got {points.shape}")

        smoothed = smooth_points(
            points,
            k=args.k,
            iterations=args.iterations,
            alpha=args.alpha,
            bilateral_sigma=args.bilateral_sigma,
        )
        output = points * (1.0 - args.blend) + smoothed * args.blend
        np.save(dst, output.astype(np.float32))

        if i % 20 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] {rel}")


if __name__ == "__main__":
    main()
