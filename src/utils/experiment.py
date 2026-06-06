"""Timestamped experiment run directories under experiments/."""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime
from typing import Any, Dict, Optional, TextIO


def infer_stage(task_path: str, mode: str) -> str:
    name = os.path.basename(task_path).lower().replace(".yaml", "")
    if "classify" in name or "stage1" in name or "stage_1" in name:
        return "stage1_classify"
    if "denoise" in name or "stage2" in name or "stage_2" in name:
        return "stage2_denoise"
    if mode == "predict":
        return "predict"
    if "vm" in name:
        return "vm"
    return "misc"


def create_run_dir(
    stage: str,
    base: str = "experiments",
    timestamp: Optional[str] = None,
) -> str:
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, stage, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


_log_file: Optional[TextIO] = None


def setup_logging(run_dir: str, mode: str) -> str:
    """Open run log file; terminal output is not mirrored."""
    global _log_file
    log_path = os.path.join(run_dir, f"{mode}.log")
    _log_file = open(log_path, "a", encoding="utf-8")
    write_run_log(f"run_dir={run_dir}")
    write_run_log(f"log={log_path}")
    print(f"\033[92m[experiment] run_dir={run_dir}\033[0m")
    print(f"\033[92m[experiment] log={log_path}\033[0m")
    return log_path


def write_run_log(message: str) -> None:
    global _log_file
    if _log_file is None:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _log_file.write(f"[{ts}] {message}\n")
    _log_file.flush()


def close_logging() -> None:
    global _log_file
    if _log_file is not None:
        _log_file.close()
        _log_file = None


def save_run_manifest(
    run_dir: str,
    task_path: str,
    resolved: Dict[str, Any],
) -> None:
    import yaml

    config_dir = os.path.join(run_dir, "config")
    os.makedirs(config_dir, exist_ok=True)

    task_yaml = task_path if task_path.endswith(".yaml") else f"{task_path}.yaml"
    if os.path.isfile(task_yaml):
        shutil.copy2(task_yaml, os.path.join(config_dir, os.path.basename(task_yaml)))

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task_path": os.path.abspath(task_yaml),
        "run_dir": os.path.abspath(run_dir),
        **resolved,
    }
    with open(os.path.join(run_dir, "manifest.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False, allow_unicode=True)


def resolve_run_layout(
    run_dir: str,
    mode: str,
    system_config: Optional[Dict[str, Any]],
    writer_config: Optional[Dict[str, Any]],
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if system_config is not None:
        system_config = dict(system_config)
        if mode == "train":
            system_config["ckpt_save_dir"] = os.path.join(run_dir, "checkpoints")
        system_config["run_dir"] = run_dir

    if writer_config is not None:
        writer_config = dict(writer_config)
        if mode == "predict":
            writer_config["save_dir"] = os.path.join(run_dir, "outputs")

    return system_config, writer_config
