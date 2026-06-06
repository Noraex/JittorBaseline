"""训练 mesh 点云磁盘缓存（对齐 ASDN jittor_competition）."""

import os
from typing import List, Optional

import numpy as np
from tqdm.auto import tqdm

try:
    import trimesh
except ImportError:
    trimesh = None


def _load_obj(path: str):
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def _sample_points(vertices, faces, num_samples: int) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0, axis=-1), axis=-1)
    areas = np.maximum(areas, 1e-12)
    probs = areas / areas.sum()
    fi = np.random.choice(len(faces), size=num_samples, p=probs)
    u = np.random.rand(num_samples, 1)
    v = np.random.rand(num_samples, 1)
    mask = u + v > 1.0
    u[mask] = 1.0 - u[mask]
    v[mask] = 1.0 - v[mask]
    tri = faces[fi]
    p0 = vertices[tri[:, 0]]
    p1 = vertices[tri[:, 1]]
    p2 = vertices[tri[:, 2]]
    return (p0 + u * (p1 - p0) + v * (p2 - p0)).astype(np.float32)


def ensure_pointcloud_cache(
    dataset_root: str,
    rel_paths: List[str],
    num_samples: int,
    cache_dir: str,
    mesh_name: str = "models/model_normalized.obj",
    split_tag: str = "train",
) -> None:
    if trimesh is None:
        return
    for rel in tqdm(rel_paths, desc=f"mesh cache {split_tag}"):
        cache_path = os.path.join(cache_dir, f"n{num_samples}", split_tag, rel + ".npy")
        if os.path.isfile(cache_path):
            continue
        obj_path = os.path.join(dataset_root, rel, mesh_name)
        if not os.path.isfile(obj_path):
            continue
        try:
            verts, faces = _load_obj(obj_path)
            pts = _sample_points(verts, faces, num_samples)
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.save(cache_path, pts)
        except Exception as ex:
            print(f"[mesh_cache] skip {rel}: {ex}")


def load_cached_points(
    cache_dir: str, num_samples: int, split_tag: str, rel: str
) -> Optional[np.ndarray]:
    path = os.path.join(cache_dir, f"n{num_samples}", split_tag, rel + ".npy")
    if os.path.isfile(path):
        pts = np.load(path)
        if pts.shape[0] == num_samples and pts.shape[1] == 3:
            return pts.astype(np.float32)
    return None
