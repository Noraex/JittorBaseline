import jittor as jt
jt.flags.use_cuda = 1

from omegaconf import OmegaConf
from tqdm import tqdm
from typing import Dict, List

import argparse
import copy
import numpy as np
import os
import random

from src.data.asset import Asset, Exporter
from src.data.dataset import DatasetConfig, DatasetConfig, PCDatasetModule
from src.data.transform import Transform
from src.model.parse import get_model
from src.system.parse import get_system, get_writer
from src.utils.experiment import (
    close_logging,
    create_run_dir,
    infer_stage,
    resolve_run_layout,
    save_run_manifest,
    setup_logging,
)

def load(task: str, path: str) -> Dict:
    if path.endswith('.yaml'):
        path = path.removesuffix('.yaml')
    path += '.yaml'
    print(f"\033[92mload {task} config: {path}\033[0m")
    return OmegaConf.to_container(OmegaConf.load(path)) # type: ignore

def debug_fn(data: PCDatasetModule):
    train_dataloader = data.train_dataloader()
    assert train_dataloader is not None, "train_dataloader is None, cannot debug"
    for batch in tqdm(train_dataloader):
        batch: List[Asset]
        # for asset in batch:
        #     Exporter.export_obj(asset.sampled_vertices, "debug.obj")
        #     Exporter.export_obj(asset.sampled_vertices_noisy, "debug_noisy.obj")
        #     exit()

if __name__ == "__main__":
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--seed", type=int, required=False, default=123)
    parser.add_argument("--exp_root", type=str, default=None, help="experiment root dir, default experiments/")
    parser.add_argument("--run_id", type=str, default=None, help="override timestamp folder name")
    parser.add_argument("--load_ckpt", type=str, default=None, help="override task load_ckpt path")
    args = parser.parse_args()
    
    # seed all
    jt.set_global_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    task = load('task', args.task)
    mode = task['mode']
    assert mode in ['train', 'predict', 'debug', 'validate']
    components = task['components']
    
    # get train/validate/predict data
    data_config = load('data', os.path.join('configs/data', components['data']))
    
    # get train dataset
    _train_dataset_config = data_config.get('train_dataset', None)
    if _train_dataset_config is not None:
        train_dataset_config = DatasetConfig.parse(**_train_dataset_config)
    else:
        train_dataset_config = None
    
    # get validate dataset
    _validate_dataset_config = data_config.get('validate_dataset', None)
    if _validate_dataset_config is not None:
        validate_dataset_config = DatasetConfig.parse(**_validate_dataset_config).split_by_cls()
    else:
        validate_dataset_config = None
        
    # get predict dataset
    _predict_dataset_config = data_config.get('predict_dataset', None)
    if _predict_dataset_config is not None:
        predict_dataset_config = DatasetConfig.parse(**_predict_dataset_config).split_by_cls()
    else:
        predict_dataset_config = None
    
    # get transform
    transform_config = load('transform', os.path.join('configs/transform', components['transform']))

    # get model
    model_config = components.get('model', None)
    if model_config is None:
        model = None
    else:
        model_config = load('model', os.path.join('configs/model', model_config))
        model = get_model(model_config=model_config, transform_config=transform_config)
    
    train_transform = (Transform.parse(**transform_config.get('train_transform', {}))) if model is None else model.get_train_transform()
    validate_transform = (Transform.parse(**transform_config.get('validate_transform', {}))) if model is None else model.get_validate_transform()
    predict_transform = (Transform.parse(**transform_config.get('predict_transform', {}))) if model is None else model.get_predict_transform()

    optimizer_config = task.get('optimizer', None)
    loss_config = task.get('loss', None)
    trainer_config = task.get('trainer', None)
    patches_per_shape = 1
    mesh_cache_dir = None
    if trainer_config is not None:
        patches_per_shape = int(trainer_config.get('patches_per_shape', 1))
        mesh_cache_dir = trainer_config.get('mesh_cache_dir', None)

    dataset_module = PCDatasetModule(
        process_fn=None if model is None else model._process_fn,
        train_dataset_config=train_dataset_config,
        validate_dataset_config=validate_dataset_config,
        predict_dataset_config=predict_dataset_config,
        train_transform=train_transform,
        validate_transform=validate_transform,
        predict_transform=predict_transform,
        debug=task.get('debug', False),
        patches_per_shape=patches_per_shape,
        mesh_cache_dir=mesh_cache_dir,
    )
    
    # load ckpt
    load_ckpt = args.load_ckpt or task.get('load_ckpt', None)
    
    if load_ckpt is not None and model is not None:
        model.load(load_ckpt)

    experiment_cfg = task.get('experiment', {}) or {}
    exp_root = args.exp_root or experiment_cfg.get('root', 'experiments')
    stage = experiment_cfg.get('stage') or infer_stage(args.task, mode)
    run_dir = None
    if mode in ('train', 'predict'):
        run_dir = create_run_dir(stage=stage, base=exp_root, timestamp=args.run_id)
        setup_logging(run_dir, mode)

    # get writer
    writer_config = task.get('writer', None)
    
    # get system
    system_config = components.get('system', None)
    if system_config is not None:
        system_config = load('system', os.path.join('configs/system', system_config))
        system_config, writer_config = resolve_run_layout(
            run_dir,
            mode,
            system_config,
            copy.deepcopy(writer_config) if writer_config is not None else None,
        )
        if run_dir is not None:
            save_run_manifest(
                run_dir,
                args.task,
                {
                    'mode': mode,
                    'stage': stage,
                    'seed': args.seed,
                    'load_ckpt': load_ckpt,
                    'checkpoints_dir': os.path.join(run_dir, 'checkpoints') if mode == 'train' else None,
                    'outputs_dir': os.path.join(run_dir, 'outputs') if mode == 'predict' else None,
                    'task': task,
                    'data': data_config,
                    'transform': transform_config,
                    'model': model_config,
                    'system': system_config,
                    'writer': writer_config,
                },
            )
        system = get_system(
            dataset_module=dataset_module,
            model=model,
            optimizer_config=copy.deepcopy(optimizer_config) if optimizer_config is not None else None,
            loss_config=loss_config,
            trainer_config=trainer_config,
            writer=get_writer(**writer_config) if writer_config is not None else None,
            **system_config,
        )
    else:
        system = None
    
    try:
        if mode == 'debug':
            debug_fn(data=dataset_module)
        elif mode == 'train':
            assert system is not None, "system is None, cannot train"
            system.train()
            if run_dir is not None:
                print(f"[experiment] checkpoints saved to {os.path.join(run_dir, 'checkpoints')}")
        elif mode == 'predict':
            assert system is not None, "system is None, cannot predict"
            system.predict()
            if run_dir is not None:
                print(f"[experiment] outputs saved to {os.path.join(run_dir, 'outputs')}")
        else:
            assert 0
    finally:
        if run_dir is not None:
            close_logging()
