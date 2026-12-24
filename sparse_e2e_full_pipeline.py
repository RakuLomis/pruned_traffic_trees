from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence
import argparse
import copy
import json

import pandas as pd
import torch

import ngi_e2e_full_pipeline as e2e
import ssl_distill_comparison as ssl
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ssl_distill_comparison import set_seed, to_jsonable
from utils.u1_config_resolver import (
    DEFAULT_U1_CONFIG_PATH,
    resolve_u1_settings,
    write_stage_config_snapshots,
)


# ==============================
# Global Editable Shortcuts (U1 Defaults)
# Edit paths in `configs/unified_cross_dataset_u1_config.yaml` (`paths:` block)
# ==============================
GLOBAL_U1_CONFIG_PATH = str(DEFAULT_U1_CONFIG_PATH.as_posix())
GLOBAL_DATASET_NAME = "cstnet_tls_1.3_tls_core_v2"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_READY_CACHE_ROOT = "./data/processed/model_ready_cache"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_OUTPUT_ROOT = "./outputs"

# Set to an existing sparse_e2e_full_pipeline timestamp dir to resume into it.
GLOBAL_RESUME_RUN_DIR = None

# Optional artifacts. Keep as None for a fresh Sparse Full -> Sparse Distilled -> Sparse Lite run.
GLOBAL_PHASE0_SPARSE_FULL_CKPT = None
GLOBAL_PHASE0_SPARSE_FULL_STAGE_A_CKPT = None
GLOBAL_PHASE0_NGI_CSV = None
GLOBAL_PHASE2_PTGD_SPEC = None
GLOBAL_PHASE3_SPARSE_DISTILLED_CKPT = None


USER_SETTINGS: Dict[str, Any] = {
    "dataset_name": GLOBAL_DATASET_NAME,
    "root_path": GLOBAL_ROOT_PATH,
    "config_path": GLOBAL_CONFIG_PATH,
    "vocab_path_override": None,
    "include_field_names": None,
    "include_label_names": None,
    "dataset_backend": "npz",
    "model_ready_cache_path": None,
    "model_ready_cache_root": GLOBAL_READY_CACHE_ROOT,
    "model_ready_cache_policy": "require",
    "packet_selection_policy": "first_n",
    "model_ready_num_workers": None,
    "model_ready_static_batch_cache_size": 4,
    "model_ready_share_memory": True,
    "data_quality_audit_path": None,
    "require_data_quality_audit": True,
    "require_clean_worktree": False,
    "output_root": GLOBAL_OUTPUT_ROOT,
    "resume_run_dir": GLOBAL_RESUME_RUN_DIR,
    "phase0_full_ckpt_path": GLOBAL_PHASE0_SPARSE_FULL_CKPT,
    "phase0_full_stage_a_ckpt_path": GLOBAL_PHASE0_SPARSE_FULL_STAGE_A_CKPT,
    "phase0_ngi_csv_path": GLOBAL_PHASE0_NGI_CSV,
    "phase2_ptgd_spec_path": GLOBAL_PHASE2_PTGD_SPEC,
    "phase3_distilled_ckpt_path": GLOBAL_PHASE3_SPARSE_DISTILLED_CKPT,
    "phase0_name": "phase0_sparse_full",
    "phase3_name": "phase3_sparse_distilled",
    "skip_phase0_train_if_ckpt_provided": True,
    "skip_phase2_build_if_spec_provided": True,
    "skip_phase3_train_if_ckpt_provided": True,
    "topk_per_expert": 5,
    "plusk_backbone_ancestors": True,
    "enabled_layers": ["ip", "tcp", "tls"],
    "use_ip_address": False,
    "use_mac_address": False,
    "use_port": False,
    "teacher_hidden_dim": 128,
    "student_hidden_dim": 32,
    "num_heads": 4,
    "dropout_rate": 0.1,
    "batch_size": 1024,
    "num_workers": 2,
    "persistent_workers": True,
    "prefetch_factor": 2,
    "stage_a_epochs": 100,
    "stage_b_epochs": 100,
    "eval_every_n_epochs": 5,
    "stage_a_selection_policy": "fixed_last",
    "ssl_objective_version": "ssl_fixed_last_flow_presence_v3",
    "stage_a_checkpoint_override": None,
    "stage_a_lr": 1e-3,
    "stage_a2_lr_factor": 0.05,
    "stage_a_weight_decay": 1e-4,
    "stage_b_lr": 5e-4,
    "stage_b_weight_decay": 1e-4,
    "stage_b_head_gate_warmup_epochs": 0,
    "stage_b_gate_lr_multiplier": 1.0,
    "stage_b_expert_lr_multiplier": 1.0,
    "stage_b_shared_embedding_lr_multiplier": 1.0,
    "stage_b_l2_sp_weight": 0.0,
    "stage_b_shared_l2_sp_weight": 0.0,
    "stage_b_l2_sp_groups": [
        "ip",
        "tcp_core",
        "tcp_options",
        "tls_record",
        "tls_handshake",
    ],
    "stage_b_route_anchor_weight": 0.0,
    "stage_b_route_anchor_tolerance": 0.05,
    "stage_b_record_group_drift_every_n_epochs": 5,
    "temperature": 0.2,
    "lambda_inst": 1.0,
    "lambda_layer": 0.2,
    "enable_layer_consistency": True,
    "layer_consistency_mode": "flow_presence",
    "layer_min_valid_flows": 2,
    "stage_a_layer_pairs": [
        {
            "experts": ["tcp_core", "tls_record"],
            "weight": 0.2,
            "min_valid_flows": 2,
            "presence_scope": "independent_flow",
            "loss_mode": "flow_nt_xent",
            "weight_schedule": "constant",
            "warmup_epochs": 1,
        }
    ],
    "enable_stage_diagnostics": False,
    "gradient_diagnostics_every_n_epochs": 5,
    "gradient_diagnostics_batches": 1,
    "enable_tcp_anchor_telemetry": False,
    "tcp_anchor_stage_a_weight": 0.0,
    "tcp_anchor_stage_b_weight": 0.0,
    "tcp_anchor_loss_mode": "ratio",
    "tcp_anchor_telemetry_mode": "full",
    "tcp_anchor_stage_a_start_epoch": 1,
    "tcp_anchor_stage_b_start_epoch": 1,
    "tcp_anchor_stage_a_warmup_epochs": 1,
    "tcp_anchor_stage_b_warmup_epochs": 1,
    "tcp_anchor_position_bin_edges": [0.0, 0.125, 0.25, 0.5, 1.0],
    "tcp_anchor_record_budgets": [1.0, 1.0, 1.0, 1.0],
    "tcp_anchor_handshake_budgets": [1.0, 1.0, 1.0, 1.0],
    "tcp_anchor_total_budgets": [1.0, 1.0, 1.0, 1.0],
    "tcp_anchor_total_weight": 1.0,
    "ssl_mask_semantics": "zero_legacy",
    "mask_ratio": 0.3,
    "enable_sink_edge_drop": True,
    "sink_drop_prob": 0.10,
    "flow_pool_mode": "max",
    # Sparse Distilled starts from Sparse Full by channel projection.
    "phase3_student_init_mode": "full_channel_projection",
    "enable_embedding_distill_phase3": False,
    # Flow-level batching (U1 defaults).
    "enable_flow_centric_batching": True,
    "flow_micro_packets_per_flow": 32,
    "flow_macro_flows_per_batch": 32,
    "enable_dynamic_flow_working_set": True,
    "target_packets_per_device_batch": 1024,
    "target_effective_flows_per_update": 32,
    "min_physical_flows_per_batch": 2,
    "stage_a_training_precision": "bf16",
    "stage_a_optimizer_impl": "adamw",
    "stage_a_concat_ssl_views": False,
    "stage_a_concat_compact_dispatch": False,
    "stage_a_telemetry_every_n_epochs": 5,
    "stage_a_telemetry_batches_per_epoch": 1,
    "stage_a_empty_cache_every_n_epochs": 1,
    "stage_a_checkpoint_every_n_epochs": 1,
    "stage_a_keep_recent_checkpoints": 2,
    "stage_a_resume_checkpoint_path": None,
    "stage_a_memory_guard_enabled": True,
    "stage_a_reserved_memory_limit_ratio": 0.80,
    "stage_a_allocated_memory_limit_ratio": 0.70,
    "stage_a_memory_growth_warmup_steps": 128,
    "stage_a_memory_growth_window_steps": 256,
    "stage_a_max_allocated_growth_bytes": 256 * 1024 * 1024,
    "stage_a_max_reserved_growth_bytes": 1024 * 1024 * 1024,
    "stage_a_post_cleanup_reserved_limit_bytes": 1024 * 1024 * 1024,
    "stage_a_heartbeat_every_n_steps": 10,
    "stage_a_batch_stall_factor": 10.0,
    "stage_a_minimum_stall_seconds": 30.0,
    "drop_last_train_flow_batch": False,
    # Field masking: ETH disabled by enabled_layers; addresses/ports disabled
    # above; SNI and all X.509 certificate fields are outside this PTT scope.
    # Field masking: ETH disabled by enabled_layers; addresses/ports disabled
    # above; SNI and all X.509 certificate fields are outside this PTT scope.
    # Dataset-specific drops (e.g., CSTNET `ip.id`) are injected automatically by U1 resolver.
    "drop_field_names": list(ssl.DEFAULT_DROP_FIELD_NAMES),
    # Paper main-table PTT-Lite defaults: d_L=20, pure logits KD (lambda_emb=0.0).
    "lite_phase_mode": "joint_kd",
    "lite_joint_d_lite_values": [20],
    "lite_joint_lambda_emb_values": [0.0],
    "lite_variant_name_map": {
        16: "Sparse-Lite-Tiny",
        20: "Sparse-Lite-Balanced",
        28: "Sparse-Lite-Performance",
    },
    "lite_joint_student_init_mode": "distilled_channel_projection",
    "lite_joint_normalize_embeddings": False,
    "lite_joint_l1_mode": "head_only",
    "lite_joint_l1_epochs": 3,
    "lite_joint_l1_lr": 5e-4,
    "lite_joint_l1_use_logits_kd": False,
    "lite_joint_l1_kd_alpha": 0.10,
    "lite_joint_l2_epochs": 100,
    "lite_joint_l2_lr": 2e-4,
    "lite_joint_kd_alpha": 0.10,
    "lite_joint_kd_temperature": 2.0,
    "lite_joint_weight_decay": 1e-4,
    "lite_select_mode": "fixed_config",
    "fixed_lite_d_lite": 20,
    "fixed_lite_lambda_emb": 0.0,
    "seed": 42,
    # Sparse execution knobs.
    "sparse_mask_mode": "presence_mask",
    "sparse_dispatch_mode": "grouped",
    "sparse_renormalize_weights": False,
    "sparse_always_keep_experts": ["ip", "tcp_core"],
    "sparse_collect_runtime_stats": False,
}


class SparseGroupedHierarchicalMoE(SparseHierarchicalMoE):
    """Default grouped sparse model used by this full sparse E2E pipeline."""

    sparse_mask_mode_default = "presence_mask"
    sparse_dispatch_mode_default = "grouped"
    sparse_renormalize_weights_default = False
    sparse_always_keep_experts_default: List[str] = ["ip", "tcp_core"]
    sparse_collect_runtime_stats_default = False

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("sparse_mask_mode", self.sparse_mask_mode_default)
        kwargs.setdefault("sparse_dispatch_mode", self.sparse_dispatch_mode_default)
        kwargs.setdefault("renormalize_sparse_weights", self.sparse_renormalize_weights_default)
        kwargs.setdefault("always_keep_experts", list(self.sparse_always_keep_experts_default))
        kwargs.setdefault("collect_runtime_stats", self.sparse_collect_runtime_stats_default)
        super().__init__(*args, **kwargs)


@contextmanager
def sparse_model_patch(cfg: e2e.E2EConfig) -> Iterator[None]:
    """Patch existing dense pipeline constructors to create SparseHierarchicalMoE."""
    old_ssl_model = ssl.HierarchicalMoE
    old_e2e_model = e2e.HierarchicalMoE
    old_ssl_set_seed = ssl.set_seed
    old_e2e_set_seed = e2e.set_seed

    def seed_consistent_fast(seed: int = 42, deterministic: bool = True) -> None:
        # Keep RNG streams fixed, but avoid torch deterministic algorithms/CuBLAS slowdowns.
        old_ssl_set_seed(seed, deterministic=False)

    SparseGroupedHierarchicalMoE.sparse_mask_mode_default = str(getattr(cfg, "sparse_mask_mode", "presence_mask"))
    SparseGroupedHierarchicalMoE.sparse_dispatch_mode_default = str(getattr(cfg, "sparse_dispatch_mode", "grouped"))
    SparseGroupedHierarchicalMoE.sparse_renormalize_weights_default = bool(getattr(cfg, "sparse_renormalize_weights", False))
    SparseGroupedHierarchicalMoE.sparse_always_keep_experts_default = list(getattr(cfg, "sparse_always_keep_experts", ["ip", "tcp_core"]))
    SparseGroupedHierarchicalMoE.sparse_collect_runtime_stats_default = bool(
        getattr(cfg, "sparse_collect_runtime_stats", False)
    )
    try:
        ssl.HierarchicalMoE = SparseGroupedHierarchicalMoE
        e2e.HierarchicalMoE = SparseGroupedHierarchicalMoE
        ssl.set_seed = seed_consistent_fast
        e2e.set_seed = seed_consistent_fast
        yield
    finally:
        ssl.HierarchicalMoE = old_ssl_model
        e2e.HierarchicalMoE = old_e2e_model
        ssl.set_seed = old_ssl_set_seed
        e2e.set_seed = old_e2e_set_seed


def build_sparse_cfg(settings: Dict[str, Any]) -> e2e.E2EConfig:
    cfg = e2e.build_cfg(settings)
    # These are dynamic attributes consumed by SparseGroupedHierarchicalMoE.
    setattr(cfg, "sparse_mask_mode", str(settings.get("sparse_mask_mode", "presence_mask")))
    setattr(cfg, "sparse_dispatch_mode", str(settings.get("sparse_dispatch_mode", "grouped")))
    setattr(cfg, "sparse_renormalize_weights", bool(settings.get("sparse_renormalize_weights", False)))
    setattr(cfg, "sparse_always_keep_experts", list(settings.get("sparse_always_keep_experts", ["ip", "tcp_core"])))
    setattr(
        cfg,
        "sparse_collect_runtime_stats",
        bool(settings.get("sparse_collect_runtime_stats", False)),
    )
    return cfg


def ensure_sparse_run_root(cfg: e2e.E2EConfig) -> Path:
    if cfg.resume_run_dir:
        run_root = Path(cfg.resume_run_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_root = Path(cfg.output_root) / cfg.dataset_name / "sparse_e2e_full_pipeline" / stamp
    run_root.mkdir(parents=True, exist_ok=True)
    return run_root


def release_phase_memory(tag: str) -> None:
    e2e.release_memory(tag)


def validate_artifact(path: Optional[Path], description: str, must_exist: bool) -> Optional[Path]:
    return e2e.validate_optional_artifact(path, description, must_exist=must_exist)


def locate_ngi_csv(
    cfg: e2e.E2EConfig,
    phase0_dir: Path,
    phase0_result: Optional[Dict[str, Any]],
    full_stage_b_ckpt: Path,
) -> Path:
    ngi_csv: Optional[Path] = None
    if cfg.phase0_ngi_csv_path:
        cand = Path(cfg.phase0_ngi_csv_path)
        if cand.exists():
            ngi_csv = cand
        else:
            raise FileNotFoundError(f"Configured phase0_ngi_csv_path does not exist: {cand}")
    if phase0_result is not None and phase0_result.get("ngi_feature_importance_csv"):
        cand = Path(phase0_result["ngi_feature_importance_csv"])
        if cand.exists():
            ngi_csv = cand
    if ngi_csv is None or not ngi_csv.exists():
        cand = phase0_dir / cfg.phase0_name / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"
        if cand.exists():
            ngi_csv = cand
    if ngi_csv is None or not ngi_csv.exists():
        for base in [full_stage_b_ckpt.parent, full_stage_b_ckpt.parent.parent, full_stage_b_ckpt.parent / cfg.phase0_name]:
            cand = base / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"
            if cand.exists():
                ngi_csv = cand
                break
    if ngi_csv is None or not ngi_csv.exists():
        raise FileNotFoundError(f"Cannot locate NGI csv from sparse phase0 around: {phase0_dir}")
    return ngi_csv


def load_phase_result(phase_dir: Path, experiment_name: str) -> Optional[Dict[str, Any]]:
    return e2e.load_result_json(phase_dir / "result.json") or e2e.load_result_json(phase_dir / experiment_name / "result.json")


def sparse_summary_row(model_name: str, result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = (result or {}).get("test_metrics", {}) if result else {}
    params = ((result or {}).get("params", {}) if result else {}) or {}
    flops = ((result or {}).get("flops_current", {}) if result else {}) or {}
    f1 = e2e.maybe_float(metrics.get("f1_macro"))
    params_total = e2e.maybe_float(params.get("total"))
    flops_forward = e2e.maybe_float(flops.get("forward_flops_per_batch"))
    return {
        "model": model_name,
        "accuracy": e2e.maybe_float(metrics.get("accuracy")),
        "f1_macro": f1,
        "loss": e2e.maybe_float(metrics.get("loss")),
        "params_total": params_total,
        "forward_flops_per_batch": flops_forward,
        "f1_per_million_params": e2e.safe_div(f1, e2e.safe_div(params_total, 1e6)),
        "f1_per_gflop": e2e.safe_div(f1, e2e.safe_div(flops_forward, 1e9) if flops_forward else None),
    }


def mean_active_sample_ratio(train_ds, always_keep_experts: List[str]) -> Optional[float]:
    mask = getattr(train_ds, "expert_presence_cache", None)
    names = list(getattr(train_ds, "expert_names", []) or [])
    if mask is None or not torch.is_tensor(mask) or mask.numel() == 0:
        return None
    active = mask.detach().float().clone()
    keep = set(str(x) for x in always_keep_experts)
    for idx, name in enumerate(names):
        if str(name) in keep and idx < active.size(1):
            active[:, idx] = 1.0
    return float(active.mean().item())


def attach_effective_flops(row: Dict[str, Any], active_ratio: Optional[float]) -> Dict[str, Any]:
    dense_equiv = e2e.maybe_float(row.get("forward_flops_per_batch"))
    row["dense_equivalent_flops_per_batch"] = dense_equiv
    row["active_sample_ratio_mean"] = active_ratio
    row["effective_sparse_flops_per_batch"] = (
        float(dense_equiv) * float(active_ratio)
        if dense_equiv is not None and active_ratio is not None
        else None
    )
    f1 = e2e.maybe_float(row.get("f1_macro"))
    eff = e2e.maybe_float(row.get("effective_sparse_flops_per_batch"))
    row["f1_per_effective_gflop"] = e2e.safe_div(f1, e2e.safe_div(eff, 1e9) if eff else None)
    return row


def run_sparse_e2e_pipeline(
    settings: Dict[str, Any],
    *,
    resolved_bundle: Optional[Mapping[str, Any]] = None,
    dry_run_snapshots: bool = False,
) -> Path:
    cfg = build_sparse_cfg(settings)
    set_seed(cfg.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_root = ensure_sparse_run_root(cfg)

    phase0_dir = run_root / "phase0_sparse_full"
    phase1_dir = run_root / "phase1_ngi"
    phase2_dir = run_root / "phase2_ptgd_spec"
    phase3_dir = run_root / "phase3_sparse_distilled"
    phase4_joint_dir = run_root / "phase4_sparse_lite_joint_kd"
    for directory in (phase0_dir, phase1_dir, phase2_dir, phase3_dir, phase4_joint_dir):
        directory.mkdir(parents=True, exist_ok=True)

    phase0_preview_cfg = e2e.build_ssl_run_cfg(cfg, enable_embedding_distill=False)
    phase3_preview_cfg = e2e.build_ssl_run_cfg(
        cfg, enable_embedding_distill=cfg.enable_embedding_distill_phase3
    )
    phase3_preview_cfg.student_init_mode = str(cfg.phase3_student_init_mode)
    phase3_preview_cfg.init_student_metadata_path = str(
        phase3_dir / "student_init_projection_metadata.json"
    )
    bundle_for_snapshot = (
        dict(resolved_bundle)
        if resolved_bundle is not None
        else {
            "profile_id": "USER_SETTINGS",
            "schema_version": 2,
            "dataset_name": cfg.dataset_name,
            "view_id": "custom",
            "view_dir": None,
            "u1_config_file": None,
            "view_manifest_file": None,
            "vocab_file": None,
            "field_config_file": None,
            "settings": settings,
        }
    )
    snapshot_files = write_stage_config_snapshots(
        run_root,
        resolved_bundle=bundle_for_snapshot,
        cfg=cfg,
        phase0_run_cfg=phase0_preview_cfg,
        phase3_run_cfg=phase3_preview_cfg,
    )

    (run_root / "run_config.json").write_text(
        json.dumps(
            to_jsonable(
                {
                    "config": asdict(cfg),
                    "user_settings": settings,
                    "config_snapshots": snapshot_files,
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if dry_run_snapshots:
        print("[dry-run] wrote stage config snapshots under:", run_root / "config_snapshots")
        return run_root

    full_stage_a_ckpt = Path(cfg.phase0_full_stage_a_ckpt_path) if cfg.phase0_full_stage_a_ckpt_path else None
    full_stage_b_ckpt = Path(cfg.phase0_full_ckpt_path) if cfg.phase0_full_ckpt_path else None
    full_stage_a_ckpt = validate_artifact(full_stage_a_ckpt, "phase0 sparse full stage-A checkpoint", cfg.skip_phase0_train_if_ckpt_provided)
    full_stage_b_ckpt = validate_artifact(full_stage_b_ckpt, "phase0 sparse full stage-B checkpoint", cfg.skip_phase0_train_if_ckpt_provided)

    phase0_result: Optional[Dict[str, Any]] = None
    phase3_result: Optional[Dict[str, Any]] = None
    lite_rows: List[Dict[str, Any]] = []

    with sparse_model_patch(cfg):
        if full_stage_b_ckpt is None or not cfg.skip_phase0_train_if_ckpt_provided:
            set_seed(cfg.seed, deterministic=False)
            phase0_cfg = e2e.build_ssl_run_cfg(cfg, enable_embedding_distill=False)
            phase0_result = ssl.run_single_experiment(cfg.phase0_name, None, phase0_cfg, phase0_dir, device)
            (phase0_dir / "result.json").write_text(json.dumps(to_jsonable(phase0_result), indent=2, ensure_ascii=False), encoding="utf-8")
            full_stage_a_ckpt = Path(phase0_result["checkpoints"]["best_stage_a_val_f1"])
            full_stage_b_ckpt = Path(phase0_result["checkpoints"]["best_stage_b_val_f1"])
            release_phase_memory("after_phase0_sparse_full_train")
        else:
            phase0_result = load_phase_result(phase0_dir, cfg.phase0_name)

        if full_stage_b_ckpt is None or not full_stage_b_ckpt.exists():
            raise RuntimeError(f"Missing sparse full checkpoint: {full_stage_b_ckpt}")
        if cfg.enable_embedding_distill_phase3 and (full_stage_a_ckpt is None or not full_stage_a_ckpt.exists()):
            raise RuntimeError(f"Missing sparse full stage-A checkpoint needed by phase3: {full_stage_a_ckpt}")

        ngi_csv = locate_ngi_csv(cfg, phase0_dir, phase0_result, full_stage_b_ckpt)
        (phase1_dir / "ngi_source.txt").write_text(str(ngi_csv), encoding="utf-8")

        ptgd_spec = Path(cfg.phase2_ptgd_spec_path) if cfg.phase2_ptgd_spec_path else None
        ptgd_spec = validate_artifact(ptgd_spec, "phase2 PTG-d spec", cfg.skip_phase2_build_if_spec_provided)
        if ptgd_spec is None or not cfg.skip_phase2_build_if_spec_provided:
            ptgd_spec, ptgd_summary = e2e.build_ptgd_from_ngi(cfg, ngi_csv, phase2_dir)
            (phase2_dir / "ptgd_meta.json").write_text(
                json.dumps(to_jsonable({"ptgd_spec": str(ptgd_spec), "ptgd_summary": str(ptgd_summary)}), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            release_phase_memory("after_phase2_ptgd_build")
        if ptgd_spec is None or not ptgd_spec.exists():
            raise RuntimeError(f"Missing PTG-d spec: {ptgd_spec}")

        distilled_ckpt = Path(cfg.phase3_distilled_ckpt_path) if cfg.phase3_distilled_ckpt_path else None
        distilled_ckpt = validate_artifact(distilled_ckpt, "phase3 sparse distilled checkpoint", cfg.skip_phase3_train_if_ckpt_provided)
        if distilled_ckpt is None or not cfg.skip_phase3_train_if_ckpt_provided:
            set_seed(cfg.seed, deterministic=False)
            phase3_cfg = e2e.build_ssl_run_cfg(cfg, enable_embedding_distill=cfg.enable_embedding_distill_phase3)
            phase3_cfg.student_init_mode = str(cfg.phase3_student_init_mode)
            phase3_cfg.init_student_metadata_path = str(phase3_dir / "student_init_projection_metadata.json")
            phase3_result = ssl.run_single_experiment(
                cfg.phase3_name,
                str(ptgd_spec),
                phase3_cfg,
                phase3_dir,
                device,
                teacher_stage_a_ckpt=full_stage_a_ckpt,
                teacher_stage_b_ckpt=full_stage_b_ckpt,
                init_student_ckpt=full_stage_b_ckpt,
            )
            (phase3_dir / "result.json").write_text(json.dumps(to_jsonable(phase3_result), indent=2, ensure_ascii=False), encoding="utf-8")
            distilled_ckpt = Path(phase3_result["checkpoints"]["best_stage_b_val_f1"])
            release_phase_memory("after_phase3_sparse_distilled_train")
        else:
            phase3_result = load_phase_result(phase3_dir, cfg.phase3_name)

        if distilled_ckpt is None or not distilled_ckpt.exists():
            raise RuntimeError(f"Missing sparse distilled checkpoint: {distilled_ckpt}")

        train_ds, train_loader, val_loader, test_loader, num_classes = e2e.build_distilled_dataloaders(cfg, str(ptgd_spec))
        sparse_distilled_active_ratio = mean_active_sample_ratio(train_ds, list(getattr(cfg, "sparse_always_keep_experts", [])))
        distilled_teacher = e2e.load_distilled_teacher_model(cfg, train_ds, num_classes, device, distilled_ckpt)
        if cfg.lite_phase_mode in ("joint_kd", "both"):
            set_seed(cfg.seed, deterministic=False)
            lite_rows.extend(
                e2e.run_lite_joint_phase(
                    cfg,
                    train_ds,
                    train_loader,
                    val_loader,
                    test_loader,
                    distilled_teacher,
                    device,
                    num_classes,
                    phase4_joint_dir,
                )
            )
        del distilled_teacher
        del train_loader
        del val_loader
        del test_loader
        del train_ds
        release_phase_memory("after_phase4_sparse_lite_joint")

    # Existing comparison helper works for sparse results because result schema is unchanged.
    comparison = e2e.build_comparison_summary(
        full_result=phase0_result,
        distilled_result=phase3_result,
        lite_rows=lite_rows,
        lite_select_mode=cfg.lite_select_mode,
        fixed_top_m=None,
        fixed_d_lite=cfg.fixed_lite_d_lite,
        fixed_lambda_emb=cfg.fixed_lite_lambda_emb,
    )
    sparse_full_active_ratio = None
    try:
        full_train_ds, _, _, _, _ = e2e.build_distilled_dataloaders(cfg, None)
        sparse_full_active_ratio = mean_active_sample_ratio(full_train_ds, list(getattr(cfg, "sparse_always_keep_experts", [])))
        del full_train_ds
        release_phase_memory("after_sparse_full_active_ratio_estimate")
    except Exception:
        sparse_full_active_ratio = None

    comparison_rows = [
        attach_effective_flops(sparse_summary_row("sparse_full", phase0_result), sparse_full_active_ratio),
        attach_effective_flops(sparse_summary_row("sparse_distilled", phase3_result), sparse_distilled_active_ratio),
    ]
    lite_pick = comparison.get("lite", {})
    comparison_rows.append(attach_effective_flops(
        {
            "model": "sparse_lite",
            "lite_variant_name": lite_pick.get("lite_variant_name"),
            "accuracy": e2e.maybe_float(lite_pick.get("metrics", {}).get("accuracy")),
            "f1_macro": e2e.maybe_float(lite_pick.get("metrics", {}).get("f1_macro")),
            "loss": e2e.maybe_float(lite_pick.get("metrics", {}).get("loss")),
            "params_total": e2e.maybe_float(lite_pick.get("params_total")),
            "forward_flops_per_batch": e2e.maybe_float(lite_pick.get("forward_flops_per_batch")),
            "f1_per_million_params": e2e.maybe_float(lite_pick.get("f1_per_million_params")),
            "f1_per_gflop": e2e.maybe_float(lite_pick.get("f1_per_gflop")),
        },
        sparse_distilled_active_ratio,
    ))
    comparison["sparse_effective_flops_rows"] = comparison_rows
    (run_root / "comparison_summary.json").write_text(json.dumps(to_jsonable(comparison), indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(run_root / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lite_rows).to_csv(run_root / "sparse_lite_summary_all.csv", index=False, encoding="utf-8-sig")

    final_obj = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_root": str(run_root),
        "config": asdict(cfg),
        "sparse_runtime": {
            "sparse_mask_mode": getattr(cfg, "sparse_mask_mode", None),
            "sparse_dispatch_mode": getattr(cfg, "sparse_dispatch_mode", None),
            "sparse_renormalize_weights": getattr(cfg, "sparse_renormalize_weights", None),
            "sparse_always_keep_experts": getattr(cfg, "sparse_always_keep_experts", None),
        },
        "artifacts": {
            "config_snapshots_dir": str(run_root / "config_snapshots"),
            "phase0_sparse_full_ckpt": str(full_stage_b_ckpt),
            "phase1_ngi_csv": str(ngi_csv),
            "phase2_ptgd_spec": str(ptgd_spec),
            "phase3_sparse_distilled_ckpt": str(distilled_ckpt),
            "phase4_sparse_lite_joint_kd_summary": str(phase4_joint_dir / "lite_joint_kd_summary.csv"),
            "sparse_lite_summary_all": str(run_root / "sparse_lite_summary_all.csv"),
            "comparison_summary_json": str(run_root / "comparison_summary.json"),
            "comparison_summary_csv": str(run_root / "comparison_summary.csv"),
        },
    }
    (run_root / "summary_all.json").write_text(json.dumps(to_jsonable(final_obj), indent=2, ensure_ascii=False), encoding="utf-8")
    release_phase_memory("after_sparse_pipeline_all")
    print("[done] sparse run_root:", run_root)
    return run_root


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified U1 end-to-end training pipeline: PTT-Full -> PTG-D -> PTT-Distilled -> PTT-Lite."
    )
    parser.add_argument(
        "--u1-config",
        type=Path,
        default=Path(GLOBAL_U1_CONFIG_PATH),
        help="Path to unified U1 YAML config (default: configs/unified_cross_dataset_u1_config.yaml).",
    )
    parser.add_argument(
        "--use-internal-settings",
        action="store_true",
        help="Use internal USER_SETTINGS dict directly instead of resolving --u1-config.",
    )
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name or alias (e.g., cstnet_tls_1.3_tls_core_v2, CipherSpectrum_tls_core_v2).")
    parser.add_argument("--view", type=str, default=None, help="Dataset view ID (default from U1 YAML: D2).")
    parser.add_argument("--data-root", type=Path, default=None, help="Override relative data_root.")
    parser.add_argument("--view-dir", type=Path, default=None, help="Override D2 view manifest directory.")
    parser.add_argument("--ready-cache-root", type=Path, default=None, help="Override NPZ model-ready cache root.")
    parser.add_argument("--ready-cache-path", type=Path, default=None, help="Explicit ready cache directory.")
    parser.add_argument("--output-root", type=Path, default=None, help="Override output root directory.")
    parser.add_argument("--dataset-backend", choices=["npz", "csv", "auto"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--topk-per-expert", type=int, default=None)
    parser.add_argument("--d-lite", type=int, default=None)
    parser.add_argument("--lambda-emb", type=float, default=None)
    parser.add_argument("--kd-alpha", type=float, default=None)
    parser.add_argument("--stage-a-epochs", type=int, default=None)
    parser.add_argument("--stage-b-epochs", type=int, default=None)
    parser.add_argument("--lite-l1-epochs", type=int, default=None)
    parser.add_argument("--lite-l2-epochs", type=int, default=None)
    parser.add_argument("--resume-run-dir", type=Path, default=None)
    parser.add_argument("--phase0-ckpt", type=Path, default=None)
    parser.add_argument("--phase0-stage-a-ckpt", type=Path, default=None)
    parser.add_argument("--phase0-ngi-csv", type=Path, default=None)
    parser.add_argument("--phase2-ptgd-spec", type=Path, default=None)
    parser.add_argument("--phase3-ckpt", type=Path, default=None)
    parser.add_argument("--no-require-audit", action="store_true", help="Disable strict data quality audit preflight (for synthetic/custom data).")
    parser.add_argument("--dry-run-snapshots", action="store_true", help="Resolve U1 config, write stage config snapshots, and exit.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cli_overrides: Dict[str, Any] = {}
    if args.seed is not None:
        cli_overrides["seed"] = int(args.seed)
    if args.topk_per_expert is not None:
        cli_overrides["topk_per_expert"] = int(args.topk_per_expert)
    if args.d_lite is not None:
        cli_overrides["fixed_lite_d_lite"] = int(args.d_lite)
        cli_overrides["lite_joint_d_lite_values"] = [int(args.d_lite)]
    if args.lambda_emb is not None:
        cli_overrides["fixed_lite_lambda_emb"] = float(args.lambda_emb)
        cli_overrides["lite_joint_lambda_emb_values"] = [float(args.lambda_emb)]
    if args.kd_alpha is not None:
        cli_overrides["lite_joint_kd_alpha"] = float(args.kd_alpha)
        cli_overrides["kd_alpha"] = float(args.kd_alpha)
    if args.stage_a_epochs is not None:
        cli_overrides["stage_a_epochs"] = int(args.stage_a_epochs)
    if args.stage_b_epochs is not None:
        cli_overrides["stage_b_epochs"] = int(args.stage_b_epochs)
    if args.lite_l1_epochs is not None:
        cli_overrides["lite_joint_l1_epochs"] = int(args.lite_l1_epochs)
    if args.lite_l2_epochs is not None:
        cli_overrides["lite_joint_l2_epochs"] = int(args.lite_l2_epochs)
    if args.resume_run_dir is not None:
        cli_overrides["resume_run_dir"] = args.resume_run_dir.as_posix()
    if args.phase0_ckpt is not None:
        cli_overrides["phase0_full_ckpt_path"] = args.phase0_ckpt.as_posix()
    if args.phase0_stage_a_ckpt is not None:
        cli_overrides["phase0_full_stage_a_ckpt_path"] = args.phase0_stage_a_ckpt.as_posix()
    if args.phase0_ngi_csv is not None:
        cli_overrides["phase0_ngi_csv_path"] = args.phase0_ngi_csv.as_posix()
    if args.phase2_ptgd_spec is not None:
        cli_overrides["phase2_ptgd_spec_path"] = args.phase2_ptgd_spec.as_posix()
    if args.phase3_ckpt is not None:
        cli_overrides["phase3_distilled_ckpt_path"] = args.phase3_ckpt.as_posix()

    if args.use_internal_settings:
        settings = copy.deepcopy(USER_SETTINGS)
        if args.dataset is not None:
            settings["dataset_name"] = args.dataset
        if args.data_root is not None:
            settings["root_path"] = args.data_root.as_posix()
        if args.ready_cache_root is not None:
            settings["model_ready_cache_root"] = args.ready_cache_root.as_posix()
        if args.ready_cache_path is not None:
            settings["model_ready_cache_path"] = args.ready_cache_path.as_posix()
        if args.output_root is not None:
            settings["output_root"] = args.output_root.as_posix()
        if args.dataset_backend is not None:
            settings["dataset_backend"] = args.dataset_backend
        if args.no_require_audit:
            settings["require_data_quality_audit"] = False
        settings.update(cli_overrides)
        run_sparse_e2e_pipeline(
            settings,
            resolved_bundle=None,
            dry_run_snapshots=bool(args.dry_run_snapshots),
        )
        return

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
        extra_overrides=cli_overrides,
    )
    run_sparse_e2e_pipeline(
        dict(resolved["settings"]),
        resolved_bundle=resolved,
        dry_run_snapshots=bool(args.dry_run_snapshots),
    )


if __name__ == "__main__":
    main()
