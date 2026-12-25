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
    parser.add_argument("--distilled-ckpt", type=Path, default=None)
    parser.add_argument("--lite-ckpt", type=Path, default=None)
    parser.add_argument("--ptgd-spec", type=Path, default=None)
    parser.add_argument("--topk-per-expert", type=int, default=None)
    parser.add_argument("--d-lite", type=int, default=None)
    parser.add_argument("--lambda-emb", type=float, default=None)
    parser.add_argument("--kd-alpha", type=float, default=None)
    parser.add_argument("--eval-every-n-epochs", type=int, default=None)
    parser.add_argument("--phase3-stage-a-epochs", type=int, default=None)
    parser.add_argument("--phase3-warmup-epochs", type=int, default=None)
    parser.add_argument("--phase3-kd-alpha", type=float, default=None)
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
            if args.eval_every_n_epochs is not None:
                overrides["eval_every_n_epochs"] = int(args.eval_every_n_epochs)
            if args.phase3_stage_a_epochs is not None:
                overrides["phase3_stage_a_epochs"] = int(args.phase3_stage_a_epochs)
            if args.phase3_warmup_epochs is not None:
                overrides["phase3_head_gate_warmup_epochs"] = int(args.phase3_warmup_epochs)
            if args.phase3_kd_alpha is not None:
                overrides["phase3_kd_alpha"] = float(args.phase3_kd_alpha)
            if args.run_dir is not None and len(seeds) == 1:
                overrides["resume_run_dir"] = args.run_dir.as_posix()
            if args.full_ckpt is not None:
                overrides["phase0_full_ckpt_path"] = args.full_ckpt.as_posix()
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
