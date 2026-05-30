import os
import sys

import numpy as np

from straightpcf_ckpt_utils import (
    REPO_ROOT,
    STARTER_ROOT,
    build_jittor_vm,
    compare_state_dicts,
    extract_torch_state_dict,
    get_jittor_state,
    load_matched_weights,
    load_torch_checkpoint,
    namespace_to_model_config,
    parser_with_ckpt,
    print_match_report,
)


def build_official_torch_vm(ckpt):
    import torch

    straightpcf_root = os.path.join(REPO_ROOT, "StraightPCF")
    if straightpcf_root not in sys.path:
        sys.path.insert(0, straightpcf_root)
    from models.vm import VelocityModule

    model = VelocityModule(ckpt["args"])
    model.load_state_dict(extract_torch_state_dict(ckpt), strict=True)
    model.eval()
    return model


def main():
    parser = parser_with_ckpt("Compare one VM forward pass between official PyTorch and Jittor.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-points", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()

    import torch
    import jittor as jt

    ckpt = load_torch_checkpoint(args.torch_ckpt)
    torch_state = extract_torch_state_dict(ckpt)
    model_config = namespace_to_model_config(ckpt.get("args", {}))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    jt.set_global_seed(args.seed)

    torch_model = build_official_torch_vm(ckpt)
    jt_model = build_jittor_vm(model_config)
    report = compare_state_dicts(torch_state, get_jittor_state(jt_model))
    print_match_report(report)
    if report.missing_in_jittor or report.shape_mismatch:
        raise SystemExit("Cannot run alignment before all migratable parameters match.")

    load_matched_weights(jt_model, torch_state, report)
    jt_model.eval()

    x_np = np.random.RandomState(args.seed).normal(
        loc=0.0, scale=0.1, size=(args.batch_size, args.num_points, 3)
    ).astype(np.float32)

    with torch.no_grad():
        torch_out, _ = torch_model.denoise_langevin_dynamics(torch.from_numpy(x_np))
        torch_np = torch_out.detach().cpu().numpy()

    with jt.no_grad():
        jt_out, _ = jt_model.denoise_langevin_dynamics(jt.array(x_np))
        jt_np = jt_out.detach().numpy()

    diff = np.abs(torch_np - jt_np)
    print("\n[FORWARD ALIGNMENT]")
    print(f"input_shape={x_np.shape}")
    print(f"torch_output_shape={torch_np.shape}")
    print(f"jittor_output_shape={jt_np.shape}")
    print(f"max_abs_error={diff.max():.8e}")
    print(f"mean_abs_error={diff.mean():.8e}")
    print(
        "Note: tiny residual differences can come from PyTorch3D/Jittor kNN tie ordering, "
        "BatchNorm numeric kernels, or topk implementation details."
    )


if __name__ == "__main__":
    main()
