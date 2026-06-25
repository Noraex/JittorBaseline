#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/pointcloud

RUN_DIR=/disk/pointcloud/submissions/ckpt42_s6_alpha085
RAW_DIR="${RUN_DIR}/raw"
FINAL_DIR="${RUN_DIR}/final"
ZIP_PATH="${RUN_DIR}/result.zip"

mkdir -p "${RUN_DIR}"

python - <<'PY'
from pathlib import Path
from omegaconf import OmegaConf

run_dir = Path("/disk/pointcloud/submissions/ckpt42_s6_alpha085")
run_dir.mkdir(parents=True, exist_ok=True)

base_model = OmegaConf.to_container(
    OmegaConf.load("configs/model/straightpcf.yaml"), resolve=True
)
base_model.update(
    {
        "predict_stage_scales": [0.9, 0.25],
        "predict_stage_iterations": [2, 1],
        "predict_patch_size": 1000,
        "predict_seed_k": 6,
        "predict_fusion_k": 1,
    }
)

data_cfg = {
    "predict_dataset": {
        "shuffle": False,
        "batch_size": 1,
        "num_workers": 8,
        "datapath": {
            "input_dataset_dir": "./dataset_test_noisy",
            "use_prob": False,
            "loader": "npy",
            "data_name": "noisy.npy",
            "ignore_check": True,
            "data_path": {"shapenet": [["./datalist/test.txt", 1.0]]},
        },
    }
}

task_cfg = {
    "mode": "predict",
    "debug": False,
    "load_ckpt": "experiments/experiments/straightpcf/checkpoint_42.pkl",
    "components": {
        "data": str(run_dir / "data_test.yaml"),
        "transform": "predict",
        "system": "straightpcf",
        "model": str(run_dir / "model_test.yaml"),
    },
    "writer": {
        "__target__": "vm",
        "save_dir": str(run_dir / "raw"),
        "save_name": "denoised",
        "output_format": "npy",
    },
}

OmegaConf.save(config=OmegaConf.create(base_model), f=str(run_dir / "model_test.yaml"))
OmegaConf.save(config=OmegaConf.create(data_cfg), f=str(run_dir / "data_test.yaml"))
OmegaConf.save(config=OmegaConf.create(task_cfg), f=str(run_dir / "task_test.yaml"))
PY

CUDA_VISIBLE_DEVICES=6 /home/miniconda/envs/jittor/bin/python \
  run.py --task "${RUN_DIR}/task_test.yaml"

rm -rf "${FINAL_DIR}"
python tools/blend_with_noisy.py \
  --denoised_dir "${RAW_DIR}" \
  --noisy_dir ./dataset_test_noisy \
  --output_dir "${FINAL_DIR}" \
  --alpha 0.85

python - <<'PY'
from pathlib import Path
import sys

test_list = [line.strip() for line in Path("datalist/test.txt").read_text().splitlines() if line.strip()]
final_dir = Path("/disk/pointcloud/submissions/ckpt42_s6_alpha085/final")
missing = []
for rel in test_list:
    path = final_dir / rel / "denoised.npy"
    if not path.exists():
        missing.append(str(path))

if missing:
    print(f"missing outputs: {len(missing)}")
    for item in missing[:20]:
        print(item)
    sys.exit(1)

count = len(list(final_dir.rglob("denoised.npy")))
print(f"verified denoised.npy files: {count}")
if count != len(test_list):
    print(f"warning: expected {len(test_list)} files from datalist/test.txt")
PY

rm -f "${ZIP_PATH}"
cd "${FINAL_DIR}"
zip -qr "${ZIP_PATH}" shapenet
echo "submission zip: ${ZIP_PATH}"
