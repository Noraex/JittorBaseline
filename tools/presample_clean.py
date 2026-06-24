"""Pre-sample normalized clean point clouds from ShapeNet OBJ files.

This is optional: online OBJ sampling remains the default and gives maximum
sample diversity. The cache is useful when mesh loading is the bottleneck.
"""

import argparse
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import trimesh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.utils import sample_vertex_groups


def _normalize(pc):
    center = (pc.max(axis=0) + pc.min(axis=0)) / 2.0
    pc = pc - center
    scale = np.sqrt((pc ** 2).sum(axis=1).max())
    return (pc / max(float(scale), 1e-12)).astype(np.float32)


def _process(task):
    dataset_root, rel_dir, obj_name, output_name, num_samples, num_vertex_samples = task
    np.random.seed(zlib.crc32(rel_dir.encode("utf-8")))
    obj_path = os.path.join(dataset_root, rel_dir, obj_name)
    output_path = os.path.join(dataset_root, rel_dir, output_name)
    if os.path.exists(output_path):
        return "skip", output_path
    mesh = trimesh.load(obj_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    pc, _, _, _ = sample_vertex_groups(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.faces),
        num_samples=num_samples,
        num_vertex_samples=num_vertex_samples,
    )
    pc = _normalize(pc)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, pc)
    return "write", output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--datalist", default="datalist/train.txt")
    parser.add_argument("--obj-name", default="models/model_normalized.obj")
    parser.add_argument("--output-name", default="models/clean.npy")
    parser.add_argument("--num-samples", type=int, default=32768)
    parser.add_argument("--num-vertex-samples", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.datalist, "r") as f:
        rel_dirs = [line.strip() for line in f if line.strip()]
    tasks = [
        (args.dataset_root, rel, args.obj_name, args.output_name,
         args.num_samples, args.num_vertex_samples)
        for rel in rel_dirs
    ]
    written = skipped = 0
    with Pool(args.workers) as pool:
        for status, path in pool.imap_unordered(_process, tasks):
            written += status == "write"
            skipped += status == "skip"
            if (written + skipped) % 100 == 0:
                print(f"processed={written + skipped} written={written} skipped={skipped}")
    print(f"done: written={written}, skipped={skipped}")


if __name__ == "__main__":
    main()
