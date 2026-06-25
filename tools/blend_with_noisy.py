import argparse
from pathlib import Path

import numpy as np


def find_denoised_files(root: Path):
    return sorted(root.rglob("denoised.npy"))


def resolve_noisy_path(noisy_root: Path, rel: Path):
    if rel.name == "denoised.npy":
        rel = rel.with_name("noisy.npy")
    return noisy_root / rel


def main():
    parser = argparse.ArgumentParser(
        description="Blend denoised point clouds back toward noisy input: output = noisy + alpha * (denoised - noisy)."
    )
    parser.add_argument("--denoised_dir", required=True)
    parser.add_argument("--noisy_dir", default="/disk/pointcloud/proxy_val/noisy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    args = parser.parse_args()

    denoised_root = Path(args.denoised_dir)
    noisy_root = Path(args.noisy_dir)
    output_root = Path(args.output_dir)
    files = find_denoised_files(denoised_root)
    if not files:
        raise FileNotFoundError(f"No denoised.npy files found under {denoised_root}")

    for denoised_path in files:
        rel = denoised_path.relative_to(denoised_root)
        noisy_path = resolve_noisy_path(noisy_root, rel)
        denoised = np.load(denoised_path).astype(np.float32)
        noisy = np.load(noisy_path).astype(np.float32)
        if denoised.shape != noisy.shape:
            raise ValueError(f"Shape mismatch for {rel}: denoised {denoised.shape}, noisy {noisy.shape}")
        out_path = output_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, (noisy + args.alpha * (denoised - noisy)).astype(np.float32))

    print(f"Wrote {len(files)} blended files to {output_root} with alpha={args.alpha}")


if __name__ == "__main__":
    main()
