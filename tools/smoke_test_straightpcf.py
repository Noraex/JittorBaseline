"""Small end-to-end StraightPCF loss/backward smoke test."""

import os
import sys
import numpy as np
import jittor as jt
from omegaconf import OmegaConf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.model.parse import get_model


def main():
    jt.flags.use_cuda = 1
    model_cfg = OmegaConf.to_container(
        OmegaConf.load("configs/model/straightpcf.yaml"), resolve=True
    )
    transform_cfg = OmegaConf.to_container(
        OmegaConf.load("configs/transform/straightpcf.yaml"), resolve=True
    )
    model_cfg["metric_num_points"] = 32
    model_cfg["predict_patch_size"] = 64
    model_cfg["predict_seed_k"] = 2
    model_cfg["predict_stage_iterations"] = [1, 1]
    model = get_model(model_config=model_cfg, transform_config=transform_cfg)

    batch_size, num_points = 1, 64
    clean = np.random.randn(batch_size, num_points, 3).astype(np.float32) * 0.2
    noisy = clean + np.random.randn(batch_size, num_points, 3).astype(np.float32) * 0.02
    time = np.asarray([0.4], dtype=np.float32)
    time_3d = time.reshape(batch_size, 1, 1)
    seed = time_3d * clean[:, :1] + (1.0 - time_3d) * noisy[:, :1]
    batch = {
        "pc_noisy_L2": jt.array(noisy),
        "pc_clean": jt.array(clean),
        "seed_points_t": jt.array(seed),
        "original_time_step": jt.array(time),
    }
    loss = model.training_step(batch)["loss"]
    value = float(loss.item())
    assert np.isfinite(value), value
    optimizer = jt.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.zero_grad()
    optimizer.backward(loss)
    model.set_predict(True)
    inference_np = np.random.randn(1, 256, 3).astype(np.float32) * 0.2
    inference_input = jt.array(inference_np)
    prediction = model.predict_step({"pc_noisy": inference_input})[0]["pc_denoised"]
    assert prediction.shape == (256, 3), prediction.shape
    assert np.isfinite(prediction).all()
    print(f"StraightPCF smoke test passed; loss={value:.6f}, prediction={prediction.shape}")


if __name__ == "__main__":
    main()
