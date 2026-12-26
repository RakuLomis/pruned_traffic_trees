from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cpu_sparse_moe_benchmark as cpu_bench
import eval_sparse_moe_v0 as ptt_eval
import sparse_e2e_full_pipeline as sparse_e2e
from utils.ptt_family_loader import VALID_PTT_ROLES
from utils.u1_config_resolver import DEFAULT_U1_CONFIG_PATH, load_u1_yaml, resolve_u1_settings


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified U1 experiment entrypoint for PTT-Full, PTT-Distilled, and PTT-Lite."
    )
    parser.add_argument(
        "mode",
        choices=["e2e", "eval", "cpu-bench", "snapshots"],
        help="Execution mode: full E2E training (`e2e`), 3-model evaluation (`eval`), CPU latency benchmark (`cpu-bench`), or stage config snapshot export (`snapshots`).",
    )
    parser.add_argument("--u1-config", type=Path, default=DEFAULT_U1_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name or alias (e.g. cstnet_tls_1.3_tls_core_v2, CipherSpectrum_tls_core_v2).")
    parser.add_argument("--view", type=str, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--view-dir", type=Path, default=None)
    parser.add_argument("--ready-cache-root", type=Path, default=None)
    parser.add_argument("--ready-cache-path", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--dataset-backend", choices=["npz", "csv", "auto"], default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="One or more random seeds (default: single seed from U1 runtime.default_seed).")
    parser.add_argument("--run-dir", type=Path, default=None, help="Existing run directory (required for `eval` / `cpu-bench`, optional resume dir for `e2e`).")
    parser.add_argument("--models", nargs="+", default=list(VALID_PTT_ROLES), choices=list(VALID_PTT_ROLES))
    parser.add_argument("--full-ckpt", type=Path, default=None)
    parser.add_argument("--phase0-stage-a-ckpt", type=Path, default=None)
    parser.add_argument("--distilled-ckpt", type=Path, default=None)
    parser.add_argument("--lite-ckpt", type=Path, default=None)
    parser.add_argument("--ptgd-spec", type=Path, default=None)
    parser.add_argument("--topk-per-expert", type=int, default=None)
    parser.add_argument("--d-lite", type=int, default=None)
    parser.add_argument("--lambda-emb", type=float, default=None)
    parser.add_argument("--kd-alpha", type=float, default=None)
    parser.add_argument("--lite-l2-lr", type=float, default=None)
    parser.add_argument("--eval-every-n-epochs", type=int, default=None)
    parser.add_argument("--phase3-stage-a-epochs", type=int, default=None)
    parser.add_argument("--phase3-warmup-epochs", type=int, default=None)
    parser.add_argument("--phase3-kd-alpha", type=float, default=None)
    parser.add_argument("--counter-mode", choices=["legacy_raw", "flow_relative_v2"], default=None)
    parser.add_argument("--numerical-mode", choices=["legacy_bn", "presence_norm_v2"], default=None)
    parser.add_argument("--ssl-mask-semantics", choices=["zero_legacy", "explicit_token"], default=None)
    parser.add_argument("--ptg-root-mode", choices=["legacy_global_root", "legacy_root", "expert_subtree_root_v2"], default=None)
    parser.add_argument("--sink-in-readout", choices=["true", "false"], default=None)
    parser.add_argument("--enforce-physical-only-batch", choices=["true", "false"], default=None)
    parser.add_argument("--optimizer-no-decay-gates", choices=["true", "false"], default=None)
    parser.add_argument("--gate-lr-multiplier", type=float, default=None)
    parser.add_argument("--field-gate-entropy-weight", type=float, default=None)
    parser.add_argument("--ngi-salience-mode", choices=["legacy_all_sigmoid", "physical_temp_ngi_v2"], default=None)
    parser.add_argument("--ngi-temperature", type=float, default=None)
    parser.add_argument("--router-z-weight", type=float, default=None)
    parser.add_argument("--router-floor-weight", type=float, default=None)
    parser.add_argument("--router-floor-tau", type=float, default=None)
    parser.add_argument("--flow-readout-mode", choices=["legacy_mean_logits", "direction_5view_v2"], default=None)
    parser.add_argument("--prune-unused-field-embedders", choices=["true", "false"], default=None)
    parser.add_argument("--flow-loss-mode", choices=["ce", "class_balanced_focal"], default=None)
    parser.add_argument("--informative-packet-aux-weight", type=float, default=None)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--bench-steps", type=int, default=None)
    parser.add_argument("--no-require-audit", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> List[Path]:
    args = build_arg_parser().parse_args(argv)
    if args.mode in {"e2e", "snapshots"}:
        u1 = load_u1_yaml(args.u1_config)
        default_seed = int((u1.get("runtime") or {}).get("default_seed", 42))
        seeds = list(args.seeds) if args.seeds else [default_seed]
        run_roots: List[Path] = []
        for seed in seeds:
            overrides: Dict[str, Any] = {"seed": int(seed)}
            if args.topk_per_expert is not None:
                overrides["topk_per_expert"] = int(args.topk_per_expert)
            if args.d_lite is not None:
                overrides["fixed_lite_d_lite"] = int(args.d_lite)
                overrides["lite_joint_d_lite_values"] = [int(args.d_lite)]
            if args.lambda_emb is not None:
                overrides["fixed_lite_lambda_emb"] = float(args.lambda_emb)
                overrides["lite_joint_lambda_emb_values"] = [float(args.lambda_emb)]
            if args.kd_alpha is not None:
                overrides["lite_joint_kd_alpha"] = float(args.kd_alpha)
                overrides["kd_alpha"] = float(args.kd_alpha)
            if args.lite_l2_lr is not None:
                overrides["lite_joint_l2_lr"] = float(args.lite_l2_lr)
            if args.eval_every_n_epochs is not None:
                overrides["eval_every_n_epochs"] = int(args.eval_every_n_epochs)
            if args.phase3_stage_a_epochs is not None:
                overrides["phase3_stage_a_epochs"] = int(args.phase3_stage_a_epochs)
            if args.phase3_warmup_epochs is not None:
                overrides["phase3_head_gate_warmup_epochs"] = int(args.phase3_warmup_epochs)
            if args.phase3_kd_alpha is not None:
                overrides["phase3_kd_alpha"] = float(args.phase3_kd_alpha)
            if args.counter_mode is not None:
                overrides["counter_mode"] = str(args.counter_mode)
            if args.numerical_mode is not None:
                overrides["numerical_mode"] = str(args.numerical_mode)
            if args.ssl_mask_semantics is not None:
                overrides["ssl_mask_semantics"] = str(args.ssl_mask_semantics)
            if args.ptg_root_mode is not None:
                overrides["ptg_root_mode"] = str(args.ptg_root_mode)
            if args.sink_in_readout is not None:
                overrides["sink_in_readout"] = str(args.sink_in_readout).lower() == "true"
            if args.enforce_physical_only_batch is not None:
                overrides["enforce_physical_only_batch"] = str(args.enforce_physical_only_batch).lower() == "true"
            if args.optimizer_no_decay_gates is not None:
                overrides["optimizer_no_decay_gates"] = str(args.optimizer_no_decay_gates).lower() == "true"
            if args.gate_lr_multiplier is not None:
                overrides["stage_b_gate_lr_multiplier"] = float(args.gate_lr_multiplier)
            if args.field_gate_entropy_weight is not None:
                overrides["field_gate_entropy_weight"] = float(args.field_gate_entropy_weight)
            if args.ngi_salience_mode is not None:
                overrides["ngi_salience_mode"] = str(args.ngi_salience_mode)
            if args.ngi_temperature is not None:
                overrides["ngi_temperature"] = float(args.ngi_temperature)
            if args.router_z_weight is not None:
                overrides["router_z_weight"] = float(args.router_z_weight)
            if args.router_floor_weight is not None:
                overrides["router_floor_weight"] = float(args.router_floor_weight)
            if args.router_floor_tau is not None:
                overrides["router_floor_tau"] = float(args.router_floor_tau)
            if args.flow_readout_mode is not None:
                overrides["flow_readout_mode"] = str(args.flow_readout_mode)
            if args.prune_unused_field_embedders is not None:
                overrides["prune_unused_field_embedders"] = str(args.prune_unused_field_embedders).lower() == "true"
            if args.flow_loss_mode is not None:
                overrides["flow_loss_mode"] = str(args.flow_loss_mode)
            if args.informative_packet_aux_weight is not None:
                overrides["informative_packet_aux_weight"] = float(args.informative_packet_aux_weight)
            if args.run_dir is not None and len(seeds) == 1:
                overrides["resume_run_dir"] = args.run_dir.as_posix()
            if args.full_ckpt is not None:
                overrides["phase0_full_ckpt_path"] = args.full_ckpt.as_posix()
            if args.phase0_stage_a_ckpt is not None:
                overrides["phase0_full_stage_a_ckpt_path"] = args.phase0_stage_a_ckpt.as_posix()
                overrides["stage_a_checkpoint_override"] = args.phase0_stage_a_ckpt.as_posix()
            if args.ptgd_spec is not None:
                overrides["phase2_ptgd_spec_path"] = args.ptgd_spec.as_posix()
            if args.distilled_ckpt is not None:
                overrides["phase3_distilled_ckpt_path"] = args.distilled_ckpt.as_posix()

            resolved = resolve_u1_settings(
                u1_config_path=args.u1_config,
                dataset_name=args.dataset,
                view_id_override=args.view,
                data_root_override=args.data_root,
                view_dir_override=args.view_dir,
                ready_cache_root_override=args.ready_cache_root,
                ready_cache_path_override=args.ready_cache_path,
                output_root_override=args.output_root,
                dataset_backend_override=args.dataset_backend,
                require_audit_override=(False if args.no_require_audit else None),
                allow_missing_view_manifest=bool(args.no_require_audit),
                extra_overrides=overrides,
            )
            run_root = sparse_e2e.run_sparse_e2e_pipeline(
                dict(resolved["settings"]),
                resolved_bundle=resolved,
                dry_run_snapshots=(args.mode == "snapshots"),
            )
            run_roots.append(run_root)
        return run_roots

    if args.run_dir is None:
        raise ValueError(f"`--run-dir` is required for mode='{args.mode}'")

    forwarded: List[str] = [
        "--u1-config",
        args.u1_config.as_posix(),
        "--run-dir",
        args.run_dir.as_posix(),
        "--models",
        *args.models,
    ]
    if args.dataset is not None:
        forwarded.extend(["--dataset", args.dataset])
    if args.data_root is not None:
        forwarded.extend(["--data-root", args.data_root.as_posix()])
    if args.view_dir is not None:
        forwarded.extend(["--view-dir", args.view_dir.as_posix()])
    if args.ready_cache_root is not None:
        forwarded.extend(["--ready-cache-root", args.ready_cache_root.as_posix()])
    if args.ready_cache_path is not None:
        forwarded.extend(["--ready-cache-path", args.ready_cache_path.as_posix()])
    if args.dataset_backend is not None:
        forwarded.extend(["--dataset-backend", args.dataset_backend])
    if args.full_ckpt is not None:
        forwarded.extend(["--full-ckpt", args.full_ckpt.as_posix()])
    if args.distilled_ckpt is not None:
        forwarded.extend(["--distilled-ckpt", args.distilled_ckpt.as_posix()])
    if args.lite_ckpt is not None:
        forwarded.extend(["--lite-ckpt", args.lite_ckpt.as_posix()])
    if args.ptgd_spec is not None:
        forwarded.extend(["--ptgd-spec", args.ptgd_spec.as_posix()])
    if args.d_lite is not None:
        forwarded.extend(["--d-lite", str(args.d_lite)])
    if args.lambda_emb is not None:
        forwarded.extend(["--lambda-emb", str(args.lambda_emb)])
    if args.no_require_audit:
        forwarded.append("--no-require-audit")

    if args.mode == "eval":
        ptt_eval.main(forwarded)
    else:
        if args.cpu_threads is not None:
            forwarded.extend(["--cpu-threads", str(args.cpu_threads)])
        if args.warmup_steps is not None:
            forwarded.extend(["--warmup-steps", str(args.warmup_steps)])
        if args.bench_steps is not None:
            forwarded.extend(["--bench-steps", str(args.bench_steps)])
        cpu_bench.main(forwarded)
    return [args.run_dir]


if __name__ == "__main__":
    main()
