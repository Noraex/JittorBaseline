from dataclasses import dataclass
from jittor import dataset
from jittor.dataset import Dataset
from numpy import ndarray
from typing import List, Dict, Callable, Optional, Union

import jittor as jt
import numpy as np
import os

from .asset import Asset
from .augment import Augment
from .datapath import Datapath, LazyAsset
from .spec import ConfigSpec
from .transform import Transform
from .asdn_dataset import ASDNPatchRepeatDataset


@dataclass
class DatasetConfig(ConfigSpec):
    shuffle: bool
    batch_size: int
    num_workers: int
    datapath: Datapath
    
    @classmethod
    def parse(cls, **kwargs) -> 'DatasetConfig':
        cls.check_keys(kwargs)
        return DatasetConfig(
            shuffle=kwargs.get('shuffle', False),
            batch_size=kwargs.get('batch_size', 1),
            num_workers=kwargs.get('num_workers', 0),
            datapath=Datapath.parse(**kwargs.get('datapath')), # type: ignore
        )
    
    def split_by_cls(self) -> Dict[Optional[str], 'DatasetConfig']:
        res: Dict[Optional[str], DatasetConfig] = {}
        datapath_dict = self.datapath.split_by_cls()
        for cls, v in datapath_dict.items():
            res[cls] = DatasetConfig(
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                datapath=v,
            )
        return res

class PCDatasetModule():
    def __init__(
        self,
        process_fn: Optional[Callable[[List[Asset]], List[Dict]]]=None,
        train_dataset_config: Optional[DatasetConfig]=None,
        validate_dataset_config: Optional[Dict[Optional[str], DatasetConfig]]=None,
        predict_dataset_config: Optional[Dict[Optional[str], DatasetConfig]]=None,
        train_transform: Optional[Transform]=None,
        validate_transform: Optional[Transform]=None,
        predict_transform: Optional[Transform]=None,
        debug: bool=False,
        patches_per_shape: int=1,
        mesh_cache_dir: Optional[str]=None,
    ):
        self.process_fn                 = process_fn
        self.patches_per_shape          = max(int(patches_per_shape), 1)
        self.mesh_cache_dir             = mesh_cache_dir
        self.train_dataset_config       = train_dataset_config
        self.validate_dataset_config    = validate_dataset_config
        self.predict_dataset_config     = predict_dataset_config
        self.train_transform            = train_transform
        self.validate_transform         = validate_transform
        self.predict_transform          = predict_transform
        self.debug = debug
        
        if debug:
            print("\033[31mWARNING: debug mode\033[0m")
        
        # build train datapath
        if self.train_dataset_config is not None:
            self.train_datapath = self.train_dataset_config.datapath
        else:
            self.train_datapath = None
        
        # build validate datapath
        if self.validate_dataset_config is not None:
            self.validate_datapath = {
                cls: self.validate_dataset_config[cls].datapath
                for cls in self.validate_dataset_config
            }
        else:
            self.validate_datapath = None
        
        # build predict datapath
        if self.predict_dataset_config is not None:
            self.predict_datapath = {
                cls: self.predict_dataset_config[cls].datapath
                for cls in self.predict_dataset_config
            }
        else:
            self.predict_datapath = None
        
    def train_dataloader(self):
        if self.train_transform is not None and self.train_dataset_config is not None and self.train_datapath is not None:
            self._train_ds = PCDataset(
                data=self.train_datapath.get_data(),
                transform=self.train_transform,
                name="train",
                process_fn=self.process_fn,
                debug=self.debug,
                mesh_cache_dir=self.mesh_cache_dir,
            )
            if self.patches_per_shape > 1:
                self._train_ds = ASDNPatchRepeatDataset(
                    self._train_ds, self.patches_per_shape
                )
        else:
            return None
        return self._create_dataloader(
            dataset=self._train_ds,
            config=self.train_dataset_config,
        )

    def validate_dataloader(self):
        if self.validate_dataset_config is not None and self.validate_transform is not None and self.validate_datapath is not None:
            self._validation_ds = {}
            for cls in self.validate_datapath:
                self._validation_ds[cls] = PCDataset(
                    data=self.validate_datapath[cls].get_data(),
                    transform=self.validate_transform,
                    name=f"validate-{cls}",
                    process_fn=self.process_fn,
                    debug=self.debug,
                )
        else:
            return None
        return self._create_dataloader(
            dataset=self._validation_ds,
            config=self.validate_dataset_config,
        )
    
    def predict_dataloader(self):
        if self.predict_transform is not None and self.predict_dataset_config is not None and self.predict_datapath is not None:
            self._predict_ds = {}
            for cls in self.predict_datapath:
                self._predict_ds[cls] = PCDataset(
                    data=self.predict_datapath[cls].get_data(),
                    transform=self.predict_transform,
                    name=f"predict-{cls}",
                    process_fn=self.process_fn,
                    debug=self.debug,
                )
        else:
            return None
        return self._create_dataloader(
            dataset=self._predict_ds,
            config=self.predict_dataset_config,
        )

    def _create_dataloader(
        self,
        dataset: Union[Dataset, Dict[str, Dataset]],
        config: Union[DatasetConfig, Dict[Optional[str], DatasetConfig]],
        **kwargs,
    ) -> Union[Dataset, Dict[str, Dataset]]:
        def create_single_dataloader(dataset: Dataset, config: DatasetConfig, **kwargs):
            dataset.set_attrs(
                batch_size=config.batch_size,
                total_len=len(config.datapath),
                shuffle=config.shuffle,
                num_workers=config.num_workers,
                drop_last=False,
            )
            return dataset
        if isinstance(dataset, Dict):
            assert isinstance(config, dict)
            return {k: create_single_dataloader(v, config[k], **kwargs) for k, v in dataset.items()}
        else:
            assert isinstance(config, DatasetConfig)
            return create_single_dataloader(dataset, config, **kwargs)


class PCDataset(Dataset):
    '''
    A simple dataset class.
    '''
    def __init__(
        self,
        data: List[LazyAsset],
        transform: Transform,
        name: Optional[str]=None,
        process_fn: Optional[Callable[[List[Asset]], List[Dict]]]=None,
        debug: bool=False,
        mesh_cache_dir: Optional[str]=None,
    ):
        super().__init__()
        
        self.data       = data
        self.name       = name
        self.process_fn = process_fn
        self.transform  = transform
        self.debug      = debug
        self.mesh_cache_dir = mesh_cache_dir
        self._num_samples = 32768
        for aug in getattr(transform, "augments", []):
            if getattr(aug, "__class__", None).__name__ == "AugmentSample":
                self._num_samples = int(getattr(aug, "num_samples", self._num_samples))
        
        if not debug:
            assert self.process_fn is not None, 'missing data processing function'
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index) -> Asset:
        lazy_asset = self.data[index]
        asset = lazy_asset.load()
        if self.mesh_cache_dir and asset.vertices is not None:
            from .mesh_cache import load_cached_points

            parts = lazy_asset.path.replace("\\", "/").split("/")
            if "models" in parts:
                mi = parts.index("models")
                rel = "/".join(parts[max(0, mi - 2) : mi])
            else:
                rel = os.path.basename(os.path.dirname(lazy_asset.path))
            if self.name and self.name.startswith("validate"):
                split = "val"
            else:
                split = "train"
            cached = load_cached_points(
                self.mesh_cache_dir, self._num_samples, split, rel
            )
            if cached is not None:
                asset.sampled_vertices = cached
        self.transform.apply(asset=asset)
        return asset
    
    def _collate_fn_debug(self, batch):
        return batch # just retun a list of Asset
    
    def _collate_fn(self, batch):
        processed_batch = self.process_fn(batch) # type: ignore
        processed_batch: List[Dict]
        
        tensors_stack = {}
        tensors_cat = {}
        non_tensors = {}
        vis = {}
        def check(x):
            assert x not in vis, f"multiple keys found: {x}"
            vis[x] = True
        
        for k, v in processed_batch[0].items():
            if k == "cat":
                assert isinstance(v, dict)
                for k1 in v.keys():
                    check(k1)
                    tensors_cat[k1] = []
                    for i in range(len(processed_batch)):
                        v1 = processed_batch[i]['cat'][k1]
                        if isinstance(v1, ndarray):
                            v1 = jt.array(v1)
                        elif isinstance(v1, jt.Var):
                            v1 = v1
                        else:
                            raise ValueError(f"cannot concatenate non-tensor type of key {k1}, type: {type(v1)}")
                        tensors_cat[k1].append(v1)
            elif k == "non":
                assert isinstance(v, dict)
                for k1 in v.keys():
                    check(k1)
                    non_tensors[k1] = []
                    for i in range(len(processed_batch)):
                        v1 = processed_batch[i]['non'][k1]
                        if isinstance(v1, ndarray):
                            v1 = jt.array(v1)
                        non_tensors[k1].append(v1)
            else:
                check(k)
                tensors_stack[k] = []
                for i in range(len(processed_batch)):
                    v1 = processed_batch[i][k]
                    if isinstance(v1, ndarray):
                        v1 = jt.array(v1)
                    elif isinstance(v1, jt.Var):
                        v1 = v1
                    else:
                        raise ValueError(f"cannot stack type of key {k}, type: {type(v1)}")
                    tensors_stack[k].append(v1)
        
        collated_stack = {k: jt.stack(v) for k, v in tensors_stack.items()}
        collated_cat = {k: jt.concat(v, dim=1) for k, v in tensors_cat.items()}
        
        collated_batch = {
            **collated_stack,
            **collated_cat,
            **non_tensors,
        }
        return collated_batch
    
    def collate_batch(self, batch):
        if self.debug:
            return self._collate_fn_debug(batch)
        return self._collate_fn(batch)
