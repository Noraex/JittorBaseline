from straightpcf_ckpt_utils import (
    build_jittor_vm,
    compare_state_dicts,
    extract_torch_state_dict,
    get_jittor_state,
    load_torch_checkpoint,
    namespace_to_model_config,
    parser_with_ckpt,
    print_match_report,
    print_state_listing,
)


def main():
    parser = parser_with_ckpt("Compare official PyTorch VM checkpoint parameters with the Jittor VM.")
    args = parser.parse_args()

    ckpt = load_torch_checkpoint(args.torch_ckpt)
    torch_state = extract_torch_state_dict(ckpt)
    model_config = namespace_to_model_config(ckpt.get("args", {})) if isinstance(ckpt, dict) else namespace_to_model_config({})
    jt_model = build_jittor_vm(model_config)
    jt_state = get_jittor_state(jt_model)

    if args.print_state:
        print_state_listing("PYTORCH CHECKPOINT", torch_state)
        print_state_listing("JITTOR MODEL", jt_state)

    report = compare_state_dicts(torch_state, jt_state)
    print_match_report(report)

    if report.missing_in_jittor or report.shape_mismatch:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
