import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STARTER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def add_import_roots():
    for path in (STARTER_ROOT, REPO_ROOT):
        if path not in sys.path:
            sys.path.insert(0, path)


def namespace_to_model_config(args) -> Dict:
    if isinstance(args, dict):
        src = dict(args)
    else:
        src = vars(args)
    return {
        "__target__": "VelocityModule",
        "frame_knn": int(src.get("frame_knn", 32)),
        "num_train_points": int(src.get("num_train_points", 128)),
        "feat_embedding_dim": int(src.get("feat_embedding_dim", 256)),
        "decoder_hidden_dim": int(src.get("decoder_hidden_dim", 64)),
        "dsm_sigma": float(src.get("dsm_sigma", 0.01)),
    }


def default_transform_config() -> Dict:
    return {}


def load_torch_checkpoint(path: str):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def extract_torch_state_dict(ckpt) -> Dict[str, object]:
    if hasattr(ckpt, "state_dict"):
        state = ckpt.state_dict()
    elif isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in ckpt and hasattr(ckpt[key], "items"):
                state = ckpt[key]
                break
        else:
            state = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint object: {type(ckpt)!r}")

    cleaned = {}
    for key, value in state.items():
        name = key
        for prefix in ("module.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        cleaned[name] = value
    return cleaned


def torch_tensor_to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def build_jittor_vm(model_config: Dict):
    add_import_roots()
    from src.model.vm import VelocityModule

    cfg = dict(model_config)
    cfg.pop("__target__", None)
    return VelocityModule(model_config=cfg, transform_config=default_transform_config())


def get_jittor_state(model) -> Dict[str, object]:
    state = model.state_dict()
    return dict(state)


def shape_of(value) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.shape)


@dataclass
class MatchResult:
    matched: List[Tuple[str, str]]
    missing_in_jittor: List[str]
    missing_in_torch: List[str]
    shape_mismatch: List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]]
    skipped: List[Tuple[str, str]]


def candidate_jittor_keys(torch_key: str) -> Iterable[str]:
    yield torch_key
    if torch_key.startswith("velocity_nets."):
        yield torch_key.replace("velocity_nets.", "velocity_nets.", 1)


def compare_state_dicts(torch_state: Dict[str, object], jt_state: Dict[str, object]) -> MatchResult:
    matched = []
    missing_in_jittor = []
    shape_mismatch = []
    skipped = []
    used_jt = set()

    for t_key, t_value in torch_state.items():
        if t_key.endswith("num_batches_tracked"):
            skipped.append((t_key, "BatchNorm num_batches_tracked is PyTorch-only"))
            continue

        t_shape = shape_of(t_value)
        jt_key = next((cand for cand in candidate_jittor_keys(t_key) if cand in jt_state), None)
        if jt_key is None:
            missing_in_jittor.append(t_key)
            continue

        j_shape = shape_of(jt_state[jt_key])
        if t_shape != j_shape:
            shape_mismatch.append((t_key, jt_key, t_shape, j_shape))
            continue

        matched.append((t_key, jt_key))
        used_jt.add(jt_key)

    missing_in_torch = [key for key in jt_state.keys() if key not in used_jt]
    return MatchResult(matched, missing_in_jittor, missing_in_torch, shape_mismatch, skipped)


def print_state_listing(title: str, state: Dict[str, object]):
    print(f"\n[{title}] {len(state)} tensors")
    for key in sorted(state.keys()):
        print(f"  {key}: {shape_of(state[key])}")


def print_match_report(report: MatchResult):
    total_checked = len(report.matched) + len(report.missing_in_jittor) + len(report.shape_mismatch)
    ratio = 0.0 if total_checked == 0 else len(report.matched) / total_checked
    print(f"\n[MATCHED] {len(report.matched)} / {total_checked} ({ratio:.2%})")
    for t_key, j_key in report.matched:
        print(f"  OK {t_key} -> {j_key}")

    print(f"\n[MISSING IN JITTOR] {len(report.missing_in_jittor)}")
    for key in report.missing_in_jittor:
        print(f"  {key}")

    print(f"\n[MISSING IN PYTORCH] {len(report.missing_in_torch)}")
    for key in report.missing_in_torch:
        print(f"  {key}")

    print(f"\n[SHAPE MISMATCH] {len(report.shape_mismatch)}")
    for t_key, j_key, t_shape, j_shape in report.shape_mismatch:
        print(f"  {t_key} -> {j_key}: torch{t_shape} vs jittor{j_shape}")

    print(f"\n[SKIPPED] {len(report.skipped)}")
    for key, reason in report.skipped:
        print(f"  {key}: {reason}")


def assign_jittor_parameter(var, array: np.ndarray):
    import jittor as jt

    var.assign(jt.array(array))


def load_matched_weights(model, torch_state: Dict[str, object], report: MatchResult):
    jt_state = get_jittor_state(model)
    for t_key, j_key in report.matched:
        array = torch_tensor_to_numpy(torch_state[t_key]).astype(np.float32, copy=False)
        assign_jittor_parameter(jt_state[j_key], array)


def save_jittor_checkpoint(model, output_path: str, source_ckpt: str, model_config: Dict):
    import jittor as jt

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    try:
        state = model.state_dict(to="numpy")
    except TypeError:
        state = {}
        for key, value in get_jittor_state(model).items():
            state[key] = value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)
    jt.save(
        {
            "state_dict": state,
            "source_checkpoint": source_ckpt,
            "model_config": model_config,
        },
        output_path,
    )


def load_jittor_checkpoint_into_model(model, checkpoint_path: str):
    import jittor as jt

    ckpt = jt.load(checkpoint_path)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    jt_state = get_jittor_state(model)
    missing = []
    mismatched = []
    for key, value in state.items():
        if key not in jt_state:
            missing.append(key)
            continue
        arr = value.detach().numpy() if hasattr(value, "detach") else np.asarray(value)
        if shape_of(jt_state[key]) != tuple(arr.shape):
            mismatched.append((key, tuple(arr.shape), shape_of(jt_state[key])))
            continue
        assign_jittor_parameter(jt_state[key], arr.astype(np.float32, copy=False))
    return missing, mismatched


def parser_with_ckpt(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--torch-ckpt", default=os.path.join(REPO_ROOT, "StraightPCF", "pretrained_vm", "ckpt_vm.pt"))
    parser.add_argument("--print-state", action="store_true")
    return parser
