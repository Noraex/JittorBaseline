import argparse
from pathlib import Path

import numpy as np


def import_open3d():
    import open3d as o3d

    return o3d


def load_points(path: Path) -> np.ndarray:
    points = np.load(path)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path} must have shape (N, 3), got {points.shape}")
    return points.astype(np.float64)


def make_cloud(o3d, points: np.ndarray, color):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.paint_uniform_color(color)
    return cloud


def save_matplotlib_preview(noisy: np.ndarray, denoised: np.ndarray, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_points = min(8000, noisy.shape[0])
    rng = np.random.default_rng(0)
    idx = rng.choice(noisy.shape[0], max_points, replace=False)

    fig = plt.figure(figsize=(12, 6), dpi=160)
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]
    for ax, points, title, color in [
        (axes[0], noisy[idx], "Noisy", "#e43d30"),
        (axes[1], denoised[idx], "Denoised", "#1677ff"),
    ]:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.25, c=color, alpha=0.75)
        ax.set_title(title)
        ax.set_axis_off()
        ax.set_box_aspect(np.ptp(points, axis=0))
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def resolve_pair(args):
    if args.noisy and args.denoised:
        return Path(args.noisy), Path(args.denoised)

    if not args.sample:
        raise ValueError("Provide either --sample or both --noisy and --denoised.")

    sample = Path(args.sample)
    noisy = Path(args.noisy_root) / sample / "noisy.npy"

    denoised_root = Path(args.denoised_root)
    candidates = [
        denoised_root / sample / "denoised.npy",
        denoised_root / Path(args.noisy_root).name / sample / "denoised.npy",
    ]
    denoised = next((p for p in candidates if p.exists()), candidates[0])
    return noisy, denoised


def main():
    parser = argparse.ArgumentParser(
        description="Visualize noisy and denoised .npy point clouds with Open3D."
    )
    parser.add_argument(
        "--sample",
        type=str,
        help="Relative sample path, e.g. shapenet/02691156/<model_id>",
    )
    parser.add_argument("--noisy", type=str, help="Path to noisy.npy")
    parser.add_argument("--denoised", type=str, help="Path to denoised.npy")
    parser.add_argument("--noisy_root", type=str, default="dataset_test_noisy")
    parser.add_argument("--denoised_root", type=str, default="results")
    parser.add_argument(
        "--mode",
        choices=["overlay", "side_by_side", "denoised"],
        default="side_by_side",
        help="Display mode. side_by_side is easiest for visual comparison.",
    )
    parser.add_argument(
        "--point_size",
        type=float,
        default=2.0,
        help="Open3D render point size.",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=50000,
        help="Randomly downsample for smoother interaction. Use 0 to keep all points.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for downsampling.",
    )
    parser.add_argument(
        "--save_png",
        type=str,
        default="preview.png",
        help="Fallback preview image path when Open3D cannot open a GUI window.",
    )
    args = parser.parse_args()

    noisy_path, denoised_path = resolve_pair(args)
    if not noisy_path.exists():
        raise FileNotFoundError(f"Noisy file not found: {noisy_path}")
    if not denoised_path.exists():
        raise FileNotFoundError(f"Denoised file not found: {denoised_path}")

    noisy = load_points(noisy_path)
    denoised = load_points(denoised_path)
    if noisy.shape != denoised.shape:
        raise ValueError(f"Shape mismatch: noisy {noisy.shape}, denoised {denoised.shape}")

    if args.max_points and noisy.shape[0] > args.max_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(noisy.shape[0], args.max_points, replace=False)
        noisy = noisy[idx]
        denoised = denoised[idx]

    print(f"noisy:    {noisy_path} {noisy.shape}")
    print(f"denoised: {denoised_path} {denoised.shape}")
    displacement = np.linalg.norm(denoised - noisy, axis=1)
    print(
        "displacement | "
        f"mean={displacement.mean():.6f}, "
        f"median={np.median(displacement):.6f}, "
        f"max={displacement.max():.6f}"
    )

    o3d = import_open3d()
    geometries = []
    if args.mode == "denoised":
        geometries.append(make_cloud(o3d, denoised, [0.1, 0.45, 1.0]))
    elif args.mode == "overlay":
        geometries.append(make_cloud(o3d, noisy, [1.0, 0.25, 0.15]))
        geometries.append(make_cloud(o3d, denoised, [0.1, 0.45, 1.0]))
    else:
        extent = np.ptp(np.vstack([noisy, denoised]), axis=0)
        offset = np.array([max(extent[0], 1e-3) * 1.3, 0.0, 0.0])
        geometries.append(make_cloud(o3d, noisy - offset * 0.5, [1.0, 0.25, 0.15]))
        geometries.append(make_cloud(o3d, denoised + offset * 0.5, [0.1, 0.45, 1.0]))

    vis = o3d.visualization.Visualizer()
    ok = vis.create_window(window_name="Point Cloud Denoising Viewer", width=1280, height=800)
    if not ok:
        output = Path(args.save_png)
        save_matplotlib_preview(noisy, denoised, output)
        print(f"Open3D GUI is unavailable. Saved fallback preview to: {output}")
        return
    for geometry in geometries:
        vis.add_geometry(geometry)
    render = vis.get_render_option()
    render.point_size = args.point_size
    render.background_color = np.asarray([1.0, 1.0, 1.0])
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
