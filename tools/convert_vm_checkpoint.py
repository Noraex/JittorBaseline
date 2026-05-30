import os

import numpy as np

from straightpcf_ckpt_utils import (
    STARTER_ROOT,
    build_jittor_vm,
    compare_state_dicts,
    extract_torch_state_dict,
    get_jittor_state,
    load_jittor_checkpoint_into_model,
    load_matched_weights,
    load_torch_checkpoint,
    namespace_to_model_config,
    parser_with_ckpt,
    print_match_report,
    save_jittor_checkpoint,
)


def main():
    parser = parser_with_ckpt("Convert official PyTorch VM checkpoint to a Jittor checkpoint.")
    parser.add_argument("--output", default=os.path.join(STARTER_ROOT, "checkpoints", "ckpt_vm_jittor.pkl"))
    args = parser.parse_args()

    ckpt = load_torch_checkpoint(args.torch_ckpt)
    torch_state = extract_torch_state_dict(ckpt)
    model_config = namespace_to_model_config(ckpt.get("args", {})) if isinstance(ckpt, dict) else namespace_to_model_config({})

    jt_model = build_jittor_vm(model_config)
    report = compare_state_dicts(torch_state, get_jittor_state(jt_model))
    print_match_report(report)

    if report.missing_in_jittor or report.shape_mismatch:
        raise SystemExit("Refusing to save: unresolved missing parameters or shape mismatches.")

    load_matched_weights(jt_model, torch_state, report)
    save_jittor_checkpoint(jt_model, args.output, args.torch_ckpt, model_config)
    print(f"\nSaved Jittor checkpoint: {args.output}")

    reloaded = build_jittor_vm(model_config)
    missing, mismatched = load_jittor_checkpoint_into_model(reloaded, args.output)
    if missing or mismatched:
        print("[RELOAD MISSING]", missing)
        print("[RELOAD MISMATCHED]", mismatched)
        raise SystemExit(1)

    before = get_jittor_state(jt_model)
    after = get_jittor_state(reloaded)
    max_abs = 0.0
    for key in before:
        diff = np.max(np.abs(before[key].detach().numpy() - after[key].detach().numpy()))
        max_abs = max(max_abs, float(diff))
    print(f"Reload check passed. max_abs_error={max_abs:.8e}")


if __name__ == "__main__":
    main()
