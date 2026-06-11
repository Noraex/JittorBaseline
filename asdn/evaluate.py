import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import point_cloud_utils as pcu
except Exception:
    pcu = None

try:
    import trimesh
except Exception:
    trimesh = None


def list_npy_relative(root_dir: str) -> List[str]:
    rel_paths = []
    for current_root, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".npy"):
                full = os.path.join(current_root, f)
                rel_paths.append(os.path.relpath(full, root_dir))
    rel_paths.sort()
    return rel_paths


def normalize_by_ref(ref_xyz: np.ndarray, pred_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p_max = ref_xyz.max(axis=0, keepdims=True)
    p_min = ref_xyz.min(axis=0, keepdims=True)
    center = (p_max + p_min) / 2.0
    ref_centered = ref_xyz - center
    pred_centered = pred_xyz - center
    radius = np.sqrt((ref_centered ** 2).sum(axis=1)).max()
    radius = max(float(radius), 1e-12)
    return ref_centered / radius, pred_centered / radius


def chamfer_distance(xyz_a: np.ndarray, xyz_b: np.ndarray) -> float:
    if pcu is not None:
        d_ab = pcu.k_nearest_neighbors(xyz_a, xyz_b, k=1)[0][:, 0]
        d_ba = pcu.k_nearest_neighbors(xyz_b, xyz_a, k=1)[0][:, 0]
        return float(np.mean(d_ab) + np.mean(d_ba))

    a2 = np.sum(xyz_a * xyz_a, axis=1, keepdims=True)
    b2 = np.sum(xyz_b * xyz_b, axis=1, keepdims=True).T
    dist = a2 + b2 - 2.0 * (xyz_a @ xyz_b.T)
    dist = np.clip(dist, 0.0, None)
    return float(dist.min(axis=1).mean() + dist.min(axis=0).mean())


def p2s_distance(pred_xyz: np.ndarray, mesh_path: str) -> float:
    if pcu is not None:
        v, f = pcu.load_mesh_vf(mesh_path)
        sdf, _, _ = pcu.signed_distance_to_mesh(pred_xyz, v, f)
        return float(np.mean(np.square(sdf)))

    if trimesh is None:
        raise RuntimeError("P2S needs point-cloud-utils or trimesh.")

    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    cp, _, _ = trimesh.proximity.closest_point(mesh, pred_xyz)
    d2 = np.sum((pred_xyz - cp) ** 2, axis=1)
    return float(d2.mean())


def score_from_improvement(pred_metric: float, noisy_metric: float) -> float:
    if pred_metric <= 0.0:
        return 100.0
    ratio = noisy_metric / pred_metric
    score = 100.0 * (1.0 - 1.0 / max(ratio, 1e-12))
    return float(np.clip(score, 0.0, 100.0))


def _eval_single(args) -> Dict:
    rel_path, pred_dir, gt_dir, noisy_dir, mesh_dir, verbose = args
    pred_path = os.path.join(pred_dir, rel_path)
    noisy_path = os.path.join(noisy_dir, rel_path.replace("denoised.npy", "noisy.npy"))
    gt_path = os.path.join(gt_dir, rel_path.replace("denoised.npy", "clean.npy"))

    if not os.path.exists(gt_path):
        gt_path = os.path.join(gt_dir, rel_path.replace("denoised.npy", "gt.npy"))

    pred = np.load(pred_path).astype(np.float64)
    noisy = np.load(noisy_path).astype(np.float64)
    gt = np.load(gt_path).astype(np.float64)

    if pred.shape != noisy.shape:
        raise ValueError(f"{rel_path}: pred shape {pred.shape} != noisy shape {noisy.shape}")
    if pred.shape[1] != 3:
        raise ValueError(f"{rel_path}: expected Nx3, got {pred.shape}")

    gt_u, pred_u = normalize_by_ref(gt, pred)
    _, noisy_u = normalize_by_ref(gt, noisy)

    cd_pred = chamfer_distance(pred_u, gt_u)
    cd_noisy = chamfer_distance(noisy_u, gt_u)
    cd_score = score_from_improvement(cd_pred, cd_noisy)

    p2s_pred = math.nan
    p2s_noisy = math.nan
    p2s_score = math.nan
    if mesh_dir is not None:
        mesh_rel = rel_path.replace("denoised.npy", "models/model_normalized.obj")
        mesh_path = os.path.join(mesh_dir, mesh_rel)
        p2s_pred = p2s_distance(pred_u, mesh_path)
        p2s_noisy = p2s_distance(noisy_u, mesh_path)
        p2s_score = score_from_improvement(p2s_pred, p2s_noisy)

    if verbose:
        print(
            f"[{rel_path}] cd_pred={cd_pred:.6e}, cd_noisy={cd_noisy:.6e}, "
            f"cd_score={cd_score:.2f}, p2s_score={p2s_score if not np.isnan(p2s_score) else 'NA'}"
        )

    return {
        "path": rel_path,
        "cd_pred": cd_pred,
        "cd_noisy": cd_noisy,
        "cd_score": cd_score,
        "p2s_pred": p2s_pred,
        "p2s_noisy": p2s_noisy,
        "p2s_score": p2s_score,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, required=True, help="prediction root")
    parser.add_argument("--gt_dir", type=str, required=True, help="gt point cloud root")
    parser.add_argument("--noisy_dir", type=str, required=True, help="noisy point cloud root")
    parser.add_argument("--mesh_dir", type=str, default=None, help="clean mesh root (optional)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    pred_files = list_npy_relative(args.pred_dir)
    pred_files = [p for p in pred_files if p.endswith("denoised.npy")]
    if len(pred_files) == 0:
        raise ValueError("No denoised.npy found under pred_dir.")

    tasks = [
        (rel_path, args.pred_dir, args.gt_dir, args.noisy_dir, args.mesh_dir, args.verbose)
        for rel_path in pred_files
    ]

    if args.workers and args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_eval_single, tasks))
    else:
        results = [_eval_single(t) for t in tasks]

    cd_mean = float(np.mean([x["cd_score"] for x in results]))
    if args.mesh_dir is None:
        final_score = cd_mean
        print(f"CD score (mean): {cd_mean:.4f}")
        print(f"Final score: {final_score:.4f} (mesh_dir not provided, CD-only)")
    else:
        p2s_valid = [x["p2s_score"] for x in results if not np.isnan(x["p2s_score"])]
        p2s_mean = float(np.mean(p2s_valid)) if p2s_valid else 0.0
        final_score = 0.5 * cd_mean + 0.5 * p2s_mean
        print(f"CD score (mean): {cd_mean:.4f}")
        print(f"P2S score (mean): {p2s_mean:.4f}")
        print(f"Final score: {final_score:.4f}")


if __name__ == "__main__":
    main()