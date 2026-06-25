import argparse
import json
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import evaluate_single, find_meshes, find_samples


def category_from_key(key: str) -> str:
    parts = key.split("/")
    if len(parts) >= 2 and parts[0] == "shapenet":
        return parts[1]
    return parts[0]


def read_allowed_keys(path: str):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def summarize(results, missing_pred, use_p2s):
    by_cat = defaultdict(list)
    for row in results:
        by_cat[category_from_key(row[0])].append(row)

    def summarize_rows(rows, missing=0):
        cd_scores = [r[3] for r in rows] + [0.0] * missing
        p2s_scores = [r[6] for r in rows if r[6] is not None]
        if use_p2s:
            p2s_scores += [0.0] * missing
        cd_score = float(np.mean(cd_scores)) if cd_scores else 0.0
        p2s_score = float(np.mean(p2s_scores)) if p2s_scores else 0.0
        final = 0.5 * (cd_score + p2s_score) if p2s_scores else cd_score
        return {
            "samples": len(rows) + missing,
            "valid_predictions": len(rows),
            "missing_predictions": missing,
            "cd_score": cd_score,
            "p2s_score": p2s_score,
            "final_score": final,
            "cd_pred": float(np.mean([r[1] for r in rows])) if rows else 0.0,
            "cd_noisy": float(np.mean([r[2] for r in rows])) if rows else 0.0,
            "p2s_pred": float(np.mean([r[4] for r in rows if r[4] is not None])) if rows else 0.0,
            "p2s_noisy": float(np.mean([r[5] for r in rows if r[5] is not None])) if rows else 0.0,
        }

    missing_by_cat = defaultdict(int)
    for key in missing_pred:
        missing_by_cat[category_from_key(key)] += 1

    per_class = {}
    for cat in sorted(set(by_cat.keys()) | set(missing_by_cat.keys())):
        per_class[cat] = summarize_rows(by_cat.get(cat, []), missing_by_cat.get(cat, 0))

    return {
        "overall": summarize_rows(results, len(missing_pred)),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate predictions and write overall/per-class JSON.")
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--noisy_dir", required=True)
    parser.add_argument("--mesh_dir", default="")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--datalist", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pred_filename", default="denoised.npy")
    parser.add_argument("--gt_filename", default="clean.npy")
    parser.add_argument("--noisy_filename", default="noisy.npy")
    args = parser.parse_args()

    pred_samples = find_samples(args.pred_dir, args.pred_filename)
    gt_samples = find_samples(args.gt_dir, args.gt_filename)
    noisy_samples = find_samples(args.noisy_dir, args.noisy_filename)
    allowed_keys = read_allowed_keys(args.datalist)
    if allowed_keys is not None:
        pred_samples = {k: v for k, v in pred_samples.items() if k in allowed_keys}
        gt_samples = {k: v for k, v in gt_samples.items() if k in allowed_keys}
        noisy_samples = {k: v for k, v in noisy_samples.items() if k in allowed_keys}
    use_p2s = bool(args.mesh_dir)
    mesh_samples = find_meshes(args.mesh_dir) if use_p2s else {}

    common_keys = sorted(set(pred_samples.keys()) & set(gt_samples.keys()) & set(noisy_samples.keys()))
    missing_pred = sorted(set(gt_samples.keys()) - set(pred_samples.keys()))
    tasks = [
        (key, pred_samples[key], gt_samples[key], noisy_samples[key], mesh_samples.get(key))
        for key in common_keys
    ]
    n_workers = args.workers if args.workers > 0 else min(cpu_count(), 16)
    if n_workers > 1 and len(tasks) > 1:
        with Pool(processes=n_workers) as pool:
            results = pool.map(evaluate_single, tasks)
    else:
        results = [evaluate_single(t) for t in tasks]

    summary = summarize(results, missing_pred, use_p2s)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    overall = summary["overall"]
    print(
        f"score={overall['final_score']:.4f} "
        f"cd={overall['cd_score']:.4f} "
        f"p2s={overall['p2s_score']:.4f} "
        f"samples={overall['samples']}"
    )


if __name__ == "__main__":
    main()
