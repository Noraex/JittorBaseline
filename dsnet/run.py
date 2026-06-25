import argparse
import os
import random
import sys
from copy import deepcopy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BASE_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import jittor as jt
import numpy as np
from omegaconf import OmegaConf

from src.data.dataset import DatasetConfig, PCDatasetModule
from src.system.parse import get_system, get_writer
from dsnet.model import DSNet


def load_yaml(path: str):
    if not path.endswith(".yaml"):
        path += ".yaml"
    print(f"\033[92mload config: {path}\033[0m")
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def config_path(group: str, name: str) -> str:
    return os.path.join(BASE_DIR, "configs", group, name)


def main():
    # Data and output paths are intentionally anchored at the competition root.
    os.chdir(REPO_DIR)
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    task_path = args.task if os.path.isabs(args.task) else os.path.join(BASE_DIR, args.task)
    task = load_yaml(task_path)
    seed = int(task.get("seed", 42) if args.seed is None else args.seed)
    jt.set_global_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    jt.flags.use_cuda = int(task.get("runtime", {}).get("use_cuda", 0))

    components = task["components"]
    data_cfg = load_yaml(config_path("data", components["data"]))
    transform_cfg = load_yaml(config_path("transform", components["transform"]))
    model_cfg = load_yaml(config_path("model", components["model"]))
    model_cfg.pop("__target__", None)
    model = DSNet(model_config=model_cfg, transform_config=transform_cfg)

    def dataset_cfg(key, split=False):
        raw = data_cfg.get(key)
        if raw is None:
            return None
        parsed = DatasetConfig.parse(**raw)
        return parsed.split_by_cls() if split else parsed

    dataset = PCDatasetModule(
        process_fn=model._process_fn,
        train_dataset_config=dataset_cfg("train_dataset"),
        validate_dataset_config=dataset_cfg("validate_dataset", split=True),
        predict_dataset_config=dataset_cfg("predict_dataset", split=True),
        train_transform=model.get_train_transform(),
        validate_transform=model.get_validate_transform(),
        predict_transform=model.get_predict_transform(),
        debug=bool(task.get("debug", False)),
    )
    checkpoint = task.get("load_ckpt")
    if checkpoint:
        ckpt_path = checkpoint if os.path.isabs(checkpoint) else os.path.join(BASE_DIR, checkpoint)
        model.load(ckpt_path)

    system_cfg = load_yaml(config_path("system", components["system"]))
    writer_cfg = task.get("writer")
    system = get_system(
        dataset_module=dataset,
        model=model,
        optimizer_config=deepcopy(task.get("optimizer")),
        loss_config=deepcopy(task.get("loss")),
        trainer_config=deepcopy(task.get("trainer")),
        writer=get_writer(**deepcopy(writer_cfg)) if writer_cfg else None,
        train_hyperparams=deepcopy(task),
        **system_cfg,
    )
    mode = task["mode"]
    if mode == "train":
        system.train()
    elif mode == "predict":
        system.predict()
    else:
        raise ValueError(f"unsupported mode: {mode}")


if __name__ == "__main__":
    main()
