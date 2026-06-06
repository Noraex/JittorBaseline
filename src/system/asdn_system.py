"""ASDN 训练系统：验证指标 + ReduceLROnPlateau（对齐 Lightning）."""

from collections import defaultdict
from typing import Dict, List, Optional

from tqdm import tqdm

import jittor as jt
import os

from .spec import DummySystem, _get_item
from ..utils.experiment import write_run_log


class ASDNSystem(DummySystem):
    def __init__(
        self,
        dataset_module,
        model,
        loss_config=None,
        optimizer_config=None,
        trainer_config=None,
        writer=None,
        ckpt_save_dir: str = "experiments",
        ckpt_save_name: str = "checkpoint",
        run_dir: Optional[str] = None,
    ):
        super().__init__(
            dataset_module=dataset_module,
            model=model,
            loss_config=loss_config,
            optimizer_config=optimizer_config,
            trainer_config=trainer_config,
            writer=writer,
            ckpt_save_dir=ckpt_save_dir,
            ckpt_save_name=ckpt_save_name,
            run_dir=run_dir,
        )
        tc = trainer_config or {}
        self.sched_patience = int(tc.get("sched_patience", 2))
        self.sched_factor = float(tc.get("sched_factor", 0.5))
        self.min_lr = float(tc.get("min_lr", 1e-6))
        self._best_val = float("inf")
        self._sched_wait = 0
        self._base_lr = float(optimizer_config.get("lr", 1e-4)) if optimizer_config else 1e-4

    def validation_step(self, batch):
        if hasattr(self.model, "validation_step"):
            loss_dict = self.model.validation_step(batch)
            assert isinstance(loss_dict, dict)
            assert self.loss_config is not None
            loss_sum = 0.0
            assets = batch.get("asset")
            if isinstance(assets, list) and assets and assets[0] is not None:
                cls = getattr(assets[0], "cls", "default") or "default"
            else:
                cls = "default"
            for name in loss_dict:
                if name in self.loss_config:
                    self._validation_loss[f"val/{cls}_{name}"].append(_get_item(loss_dict[name]))
                    loss_sum += self.loss_config[name] * loss_dict[name]
            self._validation_loss[f"val/{cls}_loss_sum"].append(_get_item(loss_sum))
            if not isinstance(loss_sum, jt.Var):
                return jt.array(loss_sum)
            return loss_sum
        return super().validation_step(batch)

    def on_validation_epoch_end(self):
        key = None
        for k in self._validation_loss:
            if k.endswith("_loss_sum"):
                key = k
                break
        if key is None or not self._validation_loss[key]:
            return
        val_loss = sum(self._validation_loss[key]) / len(self._validation_loss[key])
        print(f"[ASDN] epoch val_loss={val_loss:.6f}")
        write_run_log(f"epoch={self._current_epoch} val_loss={val_loss:.6f}")
        if val_loss < self._best_val - 1e-8:
            self._best_val = val_loss
            self._sched_wait = 0
        else:
            self._sched_wait += 1
            if self._sched_wait >= self.sched_patience and self.optimizer is not None:
                new_lr = max(self.optimizer.lr * self.sched_factor, self.min_lr)
                if new_lr < self.optimizer.lr - 1e-12:
                    self.optimizer.lr = new_lr
                    print(f"[ASDN] ReduceLROnPlateau -> lr={new_lr:.2e}")
                    write_run_log(f"epoch={self._current_epoch} lr={new_lr:.2e}")
                self._sched_wait = 0
        super().on_validation_epoch_end()
