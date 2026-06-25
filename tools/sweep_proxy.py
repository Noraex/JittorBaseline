import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

from omegaconf import OmegaConf


STAGE_SWEEP = [
    ([0.75], [2]),
    ([0.9], [2]),
    ([1.0], [2]),
    ([1.0, 0.2], [2, 1]),
    ([1.0, 0.35], [2, 1]),
    ([1.0, 0.5], [2, 1]),
    ([0.9, 0.25], [2, 1]),
]

ALPHAS = [0.75, 0.85, 0.95, 1.0, 1.1]


def write_yaml(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(data), f=str(path))


def run(cmd, cwd: Path, env, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(str(x) for x in cmd) + "\n")
        log.flush()
        subprocess.run(cmd, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def load_score(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["overall"]


def count_datalist(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    parser = argparse.ArgumentParser(description="Run StraightPCF proxy validation sweeps.")
    parser.add_argument("--work_dir", default="/disk/pointcloud/sweeps/proxy")
    parser.add_argument("--proxy_root", default="/disk/pointcloud/proxy_val")
    parser.add_argument("--datalist", default="datalist/proxy_validate.txt")
    parser.add_argument("--checkpoints", nargs="+", default=["experiments/straightpcf/checkpoint_86.pkl"])
    parser.add_argument("--seed-ks", nargs="+", type=int, default=[6])
    parser.add_argument("--patch-sizes", nargs="+", type=int, default=[1000])
    parser.add_argument("--fusion-ks", nargs="+", type=int, default=[1])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cuda-device", default="6")
    parser.add_argument("--predict-python-bin", default="python")
    parser.add_argument(
        "--stage-indices",
        nargs="+",
        type=int,
        default=None,
        help="Optional STAGE_SWEEP indices to run, e.g. 6 for [0.9, 0.25]/[2, 1].",
    )
    parser.add_argument("--limit-stage-sweep", type=int, default=0)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (repo / "results_proxy").unlink(missing_ok=True)
    if not (repo / "results_proxy").exists():
        os.symlink(work_dir / "results", repo / "results_proxy")

    base_model = OmegaConf.to_container(OmegaConf.load(repo / "configs/model/straightpcf.yaml"), resolve=True)
    if args.stage_indices is not None:
        stages = [STAGE_SWEEP[i] for i in args.stage_indices]
        stage_ids = args.stage_indices
    else:
        stages = STAGE_SWEEP[: args.limit_stage_sweep] if args.limit_stage_sweep else STAGE_SWEEP
        stage_ids = list(range(len(stages)))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    expected_predictions = count_datalist(args.datalist)

    rows = []
    summary_csv = work_dir / "summary.csv"
    for ckpt in args.checkpoints:
        ckpt_name = Path(ckpt).parent.name + "_" + Path(ckpt).stem
        for stage_idx, (scales, iterations) in zip(stage_ids, stages):
            for seed_k in args.seed_ks:
                for patch_size in args.patch_sizes:
                    for fusion_k in args.fusion_ks:
                        run_name = (
                            f"{ckpt_name}_s{stage_idx}_seed{seed_k}_patch{patch_size}_fusion{fusion_k}"
                        )
                        run_dir = work_dir / run_name
                        pred_dir = run_dir / "pred"
                        model_cfg = dict(base_model)
                        model_cfg.update(
                            {
                                "predict_stage_scales": scales,
                                "predict_stage_iterations": iterations,
                                "predict_seed_k": seed_k,
                                "predict_patch_size": patch_size,
                                "predict_fusion_k": fusion_k,
                            }
                        )
                        data_cfg = {
                            "predict_dataset": {
                                "shuffle": False,
                                "batch_size": 1,
                                "num_workers": 8,
                                "datapath": {
                                    "input_dataset_dir": str(Path(args.proxy_root) / "noisy"),
                                    "use_prob": False,
                                    "loader": "npy",
                                    "data_name": "noisy.npy",
                                    "ignore_check": True,
                                    "data_path": {"shapenet": [[args.datalist, 1.0]]},
                                },
                            }
                        }
                        task_cfg = {
                            "mode": "predict",
                            "debug": False,
                            "load_ckpt": ckpt,
                            "components": {
                                "data": str(run_dir / "data_proxy.yaml"),
                                "transform": "predict",
                                "system": "straightpcf",
                                "model": str(run_dir / "model_proxy.yaml"),
                            },
                            "writer": {
                                "__target__": "vm",
                                "save_dir": str(pred_dir),
                                "save_name": "denoised",
                                "output_format": "npy",
                            },
                        }

                        write_yaml(run_dir / "model_proxy.yaml", model_cfg)
                        write_yaml(run_dir / "data_proxy.yaml", data_cfg)
                        write_yaml(run_dir / "task_proxy.yaml", task_cfg)
                        existing_predictions = len(list(pred_dir.rglob("denoised.npy")))
                        if existing_predictions >= expected_predictions:
                            print(f"skip_prediction={run_name} existing={existing_predictions}")
                        else:
                            run(
                                [args.predict_python_bin, "run.py", "--task", str(run_dir / "task_proxy.yaml")],
                                cwd=repo,
                                env=env,
                                log_path=run_dir / "predict.log",
                            )

                        score_json = run_dir / "score_alpha1.0.json"
                        run(
                            [
                                "python",
                                "tools/score_predictions.py",
                                "--pred_dir",
                                str(pred_dir),
                                "--gt_dir",
                                str(Path(args.proxy_root) / "gt"),
                                "--noisy_dir",
                                str(Path(args.proxy_root) / "noisy"),
                                "--mesh_dir",
                                str(Path(args.proxy_root) / "mesh"),
                                "--workers",
                                str(args.workers),
                                "--datalist",
                                args.datalist,
                                "--out_json",
                                str(score_json),
                            ],
                            cwd=repo,
                            env=env,
                            log_path=run_dir / "score_alpha1.0.log",
                        )

                        for alpha in ALPHAS:
                            if alpha == 1.0:
                                alpha_score_json = score_json
                            else:
                                blend_dir = run_dir / f"blend_alpha{alpha}"
                                alpha_score_json = run_dir / f"score_alpha{alpha}.json"
                                if blend_dir.exists():
                                    shutil.rmtree(blend_dir)
                                run(
                                    [
                                        "python",
                                        "tools/blend_with_noisy.py",
                                        "--denoised_dir",
                                        str(pred_dir),
                                        "--noisy_dir",
                                        str(Path(args.proxy_root) / "noisy"),
                                        "--output_dir",
                                        str(blend_dir),
                                        "--alpha",
                                        str(alpha),
                                    ],
                                    cwd=repo,
                                    env=env,
                                    log_path=run_dir / f"blend_alpha{alpha}.log",
                                )
                                run(
                                    [
                                        "python",
                                        "tools/score_predictions.py",
                                        "--pred_dir",
                                        str(blend_dir),
                                        "--gt_dir",
                                        str(Path(args.proxy_root) / "gt"),
                                        "--noisy_dir",
                                        str(Path(args.proxy_root) / "noisy"),
                                        "--mesh_dir",
                                        str(Path(args.proxy_root) / "mesh"),
                                        "--workers",
                                        str(args.workers),
                                        "--datalist",
                                        args.datalist,
                                        "--out_json",
                                        str(alpha_score_json),
                                    ],
                                    cwd=repo,
                                    env=env,
                                    log_path=run_dir / f"score_alpha{alpha}.log",
                                )

                            score = load_score(alpha_score_json)
                            row = {
                                "run": run_name,
                                "checkpoint": ckpt,
                                "stage_scales": scales,
                                "stage_iterations": iterations,
                                "seed_k": seed_k,
                                "patch_size": patch_size,
                                "fusion_k": fusion_k,
                                "alpha": alpha,
                                "final_score": score["final_score"],
                                "cd_score": score["cd_score"],
                                "p2s_score": score["p2s_score"],
                            }
                            rows.append(row)
                            with summary_csv.open("w", newline="", encoding="utf-8") as f:
                                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                                writer.writeheader()
                                writer.writerows(rows)

                        best = max(rows, key=lambda x: x["final_score"])
                        print(f"current_best={best}")


if __name__ == "__main__":
    main()
