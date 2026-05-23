import argparse
import os
from typing import Iterable, Tuple

import numpy as np
import trimesh
from tqdm import tqdm

from src.data.utils import sample_vertex_groups


def read_datalist(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item:
                yield item


def load_mesh(path: str) -> Tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


def normalize_with_sample(vertices: np.ndarray, sampled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p_max = sampled.max(axis=0, keepdims=True)
    p_min = sampled.min(axis=0, keepdims=True)
    center = (p_max + p_min) / 2.0
    sampled_centered = sampled - center
    radius = np.sqrt((sampled_centered ** 2).sum(axis=1)).max()
    radius = max(float(radius), 1e-12)
    return (vertices - center) / radius, sampled_centered / radius


def write_obj(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for face in faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a fixed local validation set with clean.npy, noisy.npy, and normalized meshes."
    )
    parser.add_argument("--datalist", default="./datalist/validate.txt")
    parser.add_argument("--mesh_root", default="./dataset_train")
    parser.add_argument("--out_root", default="./local_val")
    parser.add_argument("--num_samples", type=int, default=32768)
    parser.add_argument("--num_vertex_samples", type=int, default=1024)
    parser.add_argument("--noise_type", choices=["laplace", "gaussian"], default="laplace")
    parser.add_argument("--noise_std_min", type=float, default=0.005)
    parser.add_argument("--noise_std_max", type=float, default=0.020)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rel_paths = list(read_datalist(args.datalist))

    for rel in tqdm(rel_paths, desc="Building fixed validation set"):
        mesh_path = os.path.join(args.mesh_root, rel, "models", "model_normalized.obj")
        vertices, faces = load_mesh(mesh_path)

        np.random.seed(int(rng.integers(0, 2**31 - 1)))
        sampled, _, _, _ = sample_vertex_groups(
            vertices=vertices,
            faces=faces,
            num_samples=args.num_samples,
            num_vertex_samples=args.num_vertex_samples,
        )
        vertices_u, clean = normalize_with_sample(vertices, sampled)

        noise_std = float(rng.uniform(args.noise_std_min, args.noise_std_max))
        if args.noise_type == "laplace":
            noise = rng.laplace(0.0, noise_std, size=clean.shape)
        else:
            noise = rng.normal(0.0, noise_std, size=clean.shape)
        noisy = clean + noise

        gt_path = os.path.join(args.out_root, "gt", rel, "clean.npy")
        noisy_path = os.path.join(args.out_root, "noisy", rel, "noisy.npy")
        mesh_out_path = os.path.join(args.out_root, "mesh", rel, "models", "model_normalized.obj")

        os.makedirs(os.path.dirname(gt_path), exist_ok=True)
        os.makedirs(os.path.dirname(noisy_path), exist_ok=True)
        np.save(gt_path, clean.astype(np.float32))
        np.save(noisy_path, noisy.astype(np.float32))
        write_obj(mesh_out_path, vertices_u, faces)

    print(f"Fixed validation set written to: {args.out_root}")
    print("Use these roots for evaluation:")
    print(f"  --gt_dir {os.path.join(args.out_root, 'gt')}")
    print(f"  --noisy_dir {os.path.join(args.out_root, 'noisy')}")
    print(f"  --mesh_dir {os.path.join(args.out_root, 'mesh')}")


if __name__ == "__main__":
    main()
