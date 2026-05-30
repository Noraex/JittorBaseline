from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from jittor import nn
from numpy import ndarray
from omegaconf import OmegaConf
from typing import Dict, List, Optional, final

import numpy as np
import os
import jittor as jt

from ..data.asset import Asset
from ..data.transform import Transform 

@dataclass
class ModelInput():
    asset: Asset
    tokens: Optional[ndarray]=None

class ModelSpec(nn.Module, ABC):
    
    model_config: Dict
    transform_config: Dict
    
    @abstractmethod
    def __init__(self, model_config, transform_config):
        super().__init__()
        if not isinstance(model_config, dict):
            model_cfg = OmegaConf.to_container(model_config, resolve=True)
        else:
            model_cfg = model_config
        if not isinstance(transform_config, dict):
            transform_cfg = OmegaConf.to_container(transform_config, resolve=True)
        else:
            transform_cfg = transform_config
        self.model_config = model_cfg # type: ignore
        self.transform_config = transform_cfg # type: ignore
        self._is_predict = False
    
    def is_predict(self):
        return self._is_predict
    
    def set_predict(self, is_predict: bool):
        self._is_predict = is_predict
    
    @final
    def _process_fn(self, batch: List[Asset]) -> List[Dict]:
        n_batch = self.process_fn(batch)
        DEBUG = os.getenv("DEBUG") == "1"
        if DEBUG or not self.is_training():
            for k in n_batch[0].keys():
                if not isinstance(n_batch[0][k], ndarray) and not isinstance(n_batch[0][k], jt.Var):
                    continue
                s = n_batch[0][k].shape
                for i in range(1, len(n_batch)):
                    assert n_batch[i][k].shape == s, f"{k} has different shape in batch"
            for (i, b) in enumerate(batch):
                non = n_batch[i].get('non', {})
                non['asset'] = deepcopy(b)
                n_batch[i]['non'] = non
        return n_batch
    
    @abstractmethod
    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        """
        Fetch data from dataloader and turn it into Tensor objects.
        """
        raise NotImplementedError()
    
    def compile_model(self):
        """
        Compile the model. Do this before training and after loading state dicts.
        """
        pass
    
    @classmethod
    def load_ckpt(cls, checkpoint_path: str):
        model = jt.load(checkpoint_path)
        return model

    def load(self, checkpoint_path: str):
        """
        Load either a raw Jittor state dict or the wrapped checkpoint produced by
        tools/convert_vm_checkpoint.py:

            {"state_dict": ..., "source_checkpoint": ..., "model_config": ...}

        Jittor's native Module.load cannot consume that wrapper directly.
        """
        checkpoint = jt.load(checkpoint_path)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            state = checkpoint

        assert isinstance(state, dict), f"Unsupported checkpoint type: {type(checkpoint)}"

        current = self.state_dict()
        loaded = []
        missing_in_model = []
        shape_mismatch = []

        for key, value in state.items():
            if key not in current:
                missing_in_model.append(key)
                continue

            if isinstance(value, jt.Var):
                arr = value
                v_shape = tuple(value.shape)
            else:
                arr = jt.array(np.asarray(value))
                v_shape = tuple(np.asarray(value).shape)

            c_shape = tuple(current[key].shape)
            if v_shape != c_shape:
                shape_mismatch.append((key, v_shape, c_shape))
                continue

            current[key].assign(arr)
            loaded.append(key)

        missing_in_ckpt = [key for key in current.keys() if key not in state]

        print(f"[load_ckpt] {checkpoint_path}")
        print(f"[load_ckpt] loaded={len(loaded)}")
        if missing_in_model:
            print(f"[load_ckpt] skipped_not_in_model={len(missing_in_model)}")
            for key in missing_in_model:
                print(f"  not_in_model: {key}")
        if missing_in_ckpt:
            print(f"[load_ckpt] missing_in_ckpt={len(missing_in_ckpt)}")
            for key in missing_in_ckpt:
                print(f"  missing: {key}")
        if shape_mismatch:
            print(f"[load_ckpt] shape_mismatch={len(shape_mismatch)}")
            for key, ckpt_shape, model_shape in shape_mismatch:
                print(f"  mismatch: {key}: ckpt{ckpt_shape} vs model{model_shape}")
            raise ValueError("Checkpoint contains shape mismatches.")

        return self
    
    def get_train_transform(self) -> Optional[Transform]:
        cfg = self.transform_config.get('train_transform', None)
        if cfg is None:
            return None
        return Transform.parse(**cfg)
    
    def get_validate_transform(self) -> Optional[Transform]:
        cfg = self.transform_config.get('validate_transform', None)
        if cfg is None:
            return None
        return Transform.parse(**cfg)
    
    def get_predict_transform(self) -> Optional[Transform]:
        cfg = self.transform_config.get('predict_transform', None)
        if cfg is None:
            return None
        return Transform.parse(**cfg)
    
    def predict_step(self, batch: Dict) -> List[Dict]:
        raise NotImplementedError()
