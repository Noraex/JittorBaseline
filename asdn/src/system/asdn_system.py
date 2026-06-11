import os
from typing import Dict, List, Optional

import numpy as np

from .spec import DummySystem, DummyWriter
from ..data.asset import Exporter


class ASDNWriter(DummyWriter):
    def __init__(self, save_dir: str = "results_asdn", save_name: str = "denoised", output_format: str = "npy"):
        super().__init__()
        self.save_dir = save_dir
        self.save_name = save_name
        self.output_format = output_format

    def write(self, batch, prediction: List[Dict], dataset_module=None):
        for idx, asset in enumerate(batch["asset"]):
            assert asset.path is not None
            parts = os.path.normpath(asset.path).split(os.sep)
            if "shapenet" in parts:
                rel_dir = os.path.join(*parts[parts.index("shapenet"):-1])
            else:
                rel_dir = os.path.dirname(asset.path)
            dirname = os.path.join(self.save_dir, rel_dir)
            os.makedirs(dirname, exist_ok=True)
            denoised = prediction[idx]["pc_denoised"]
            if not isinstance(denoised, np.ndarray):
                denoised = denoised.numpy()
            if self.output_format == "npy":
                np.save(os.path.join(dirname, f"{self.save_name}.npy"), denoised.astype(np.float32))
            else:
                Exporter.export_obj(denoised, os.path.join(dirname, f"{self.save_name}.obj"))


class ASDNSystem(DummySystem):
    pass
