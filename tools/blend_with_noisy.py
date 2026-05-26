import argparse
from pathlib import Path

import numpy as np


def find_denoised_files(root: Path):
    return sorted(root.rglob("denoised.npy"))


def resolve_noisy_path(noisy_root: Path, rel: Path):
    parts = rel.parts
    if parts and parts[0] == noisy_root.name:
        rel = Path(*parts[1:])
    if rel.name == "denoised.npy":
        rel = rel.with_name("noisy.npy")
    return noisy_root / rel


def main():
    parser = argparse.ArgumentParser(
        description="Blend denoised point clouds back toward noisy input: output = noisy + alpha * (denoised - noisy)."
    )
    parser.add_argument("--denoised_dir", required=True, help="Directory containing denoised.npy files.")
    parser.add_argument("--noisy_dir", default="dataset_test_noisy", help="Directory containing noisy.npy files.")
    parser.add_argument("--output_dir", required=True, help="Directory to write blended denoised.npy files.")
    parser.add_argument("--alpha", type=float, required=True, help="Blend strength. 1.0 keeps denoised, 0.0 keeps noisy.")
    args = parser.parse_args()

    denoised_root = Path(args.denoised_dir)
    noisy_root = Path(args.noisy_dir)
    output_root = Path(args.output_dir)

    files = find_denoised_files(denoised_root)
    if not files:
        raise FileNotFoundError(f"No denoised.npy files found under {denoised_root}")

    written = 0
    for denoised_path in files:
        rel = denoised_path.relative_to(denoised_root)
        noisy_path = resolve_noisy_path(noisy_root, rel)
        if not noisy_path.exists():
            raise FileNotFoundError(f"Missing noisy file for {denoised_path}: expected {noisy_path}")

        denoised = np.load(denoised_path).astype(np.float32)
        noisy = np.load(noisy_path).astype(np.float32)
        if denoised.shape != noisy.shape:
            raise ValueError(f"Shape mismatch for {rel}: denoised {denoised.shape}, noisy {noisy.shape}")

        blended = noisy + args.alpha * (denoised - noisy)
        out_path = output_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, blended.astype(np.float32))
        written += 1

    print(f"Wrote {written} blended files to {output_root} with alpha={args.alpha}")


if __name__ == "__main__":
    main()
