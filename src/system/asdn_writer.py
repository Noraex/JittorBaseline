"""比赛提交格式：shapenet/.../denoised.npy"""

import os
from typing import Dict, List, Optional

import numpy as np

from .spec import DummyWriter
from ..data.asset import Asset


def submission_rel_dir(asset_path: str) -> str:
    """dataset_test_noisy/shapenet/cat/id/noisy.npy -> shapenet/cat/id"""
    norm = asset_path.replace("\\", "/")
    if "shapenet/" in norm:
        tail = norm.split("shapenet/", 1)[1]
        return os.path.join("shapenet", os.path.dirname(tail))
    return os.path.dirname(norm)


class ASDNWriter(DummyWriter):
    def __init__(
        self,
        save_dir: str = "results",
        save_name: str = "denoised",
        output_format: str = "npy",
    ):
        super().__init__()
        self.save_dir = save_dir
        self.save_name = save_name
        self.output_format = output_format

    def write(self, batch, prediction: List[Dict], dataset_module=None):
        for i, asset in enumerate(batch["asset"]):
            path = asset.path
            assert path is not None
            dirname = os.path.join(self.save_dir, submission_rel_dir(path))
            os.makedirs(dirname, exist_ok=True)
            denoised = prediction[i]["pc_denoised"]
            if not isinstance(denoised, np.ndarray):
                denoised = np.asarray(denoised)
            out_path = os.path.join(dirname, f"{self.save_name}.npy")
            np.save(out_path, denoised.astype(np.float32))
