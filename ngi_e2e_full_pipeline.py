from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import copy
import json
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.ProtocolTreeGAttention_le import (
    ClassBalancedFocalLoss,
    HierarchicalMoE,
    build_stabilized_adamw_groups,
    project_flow_readout_head,
    score_flow_readout_hidden_channels,
)
from ssl_distill_comparison import (
    DEFAULT_DROP_FIELD_NAMES,
    RunConfig,
    run_single_experiment,
    set_seed,
    seed_worker,
    move_batch_to_device,
    estimate_hierarchical_moe_flops,
    maybe_drop_fields_from_batch,
    resolve_layer_consistency_pairs,
    validate_stage_b_finetune_config,
)
from utils.data_loader_ptga_le import (
    GNNTrafficDataset,
    build_node_roles_and_readout,
    compile_expert_ptg_hierarchy,
)
from utils.dataframe_tools import protocol_tree, add_root_layer
from utils.flow_batch_components import FlowCentricBatchSampler, aggregate_logits_by_flow_tensor
from utils.metrics import calculate_metrics
from utils.model_state import adapt_gat_state_keys
from utils.unified_data_contract import (
    build_unified_dataloaders,
    resolve_available_schema_fields,
    resolve_effective_vocab_path,
)

# ==============================
# Global Editable Shortcuts
# ==============================
GLOBAL_DATASET_NAME = "cstnet_tls_1.3_tls_core_v2"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_OUTPUT_ROOT = "./outputs"
# Set these to existing paths only when intentionally resuming/reusing artifacts.
# Keeping them as None makes a fresh full -> PTG-d -> distilled -> lite run.
GLOBAL_RESUME_RUN_DIR = None
GLOBAL_PHASE0_FULL_CKPT = None
GLOBAL_PHASE0_FULL_STAGE_A_CKPT = None
GLOBAL_PHASE0_NGI_CSV = None


GLOBAL_PHASE2_PTGD_SPEC = None
GLOBAL_PHASE3_DISTILLED_CKPT = None


@dataclass
class E2EConfig:
    dataset_name: str = "cstnet_tls_1.3"
    root_path: str = "./data/processed"
    config_path: str = "./Data/fields_embedding_configs_v1.yaml"
    vocab_path_override: Optional[str] = None
    include_field_names: Optional[Tuple[str, ...]] = None
    include_label_names: Optional[Tuple[str, ...]] = None
    dataset_backend: str = "csv"
    model_ready_cache_path: Optional[str] = None
    model_ready_cache_root: Optional[str] = None
    model_ready_cache_policy: str = "require"
    packet_selection_policy: str = "first_n"
    model_ready_num_workers: Optional[int] = None
    model_ready_static_batch_cache_size: int = 4
    model_ready_share_memory: bool = True
    data_quality_audit_path: Optional[str] = None
    require_data_quality_audit: bool = False
    require_clean_worktree: bool = False
    output_root: str = "./outputs"
    resume_run_dir: Optional[str] = None

    skip_phase0_train_if_ckpt_provided: bool = True
    phase0_full_ckpt_path: Optional[str] = None
    phase0_full_stage_a_ckpt_path: Optional[str] = None
    phase0_ngi_csv_path: Optional[str] = None

    skip_phase2_build_if_spec_provided: bool = True
    phase2_ptgd_spec_path: Optional[str] = None

    skip_phase3_train_if_ckpt_provided: bool = True
    phase3_distilled_ckpt_path: Optional[str] = None

    phase0_name: str = "phase0_full"
    phase3_name: str = "phase3_distilled"

    topk_per_expert: int = 5
    plusk_backbone_ancestors: bool = True
    remove_root: bool = True
    keep_sink: bool = True
    sink_name: str = "__VIRTUAL_SINK__"

    enabled_layers: Tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    teacher_hidden_dim: int = 128
    student_hidden_dim: int = 32
    num_heads: int = 4
    dropout_rate: float = 0.1

    batch_size: int = 1024
    num_workers: int = 2
    persistent_workers: bool = True
    prefetch_factor: int = 2
    stage_a_epochs: int = 100
    stage_b_epochs: int = 100
    eval_every_n_epochs: int = 1
    stage_a_selection_policy: str = "fixed_last"
    ssl_objective_version: str = "ssl_fixed_last_flow_presence_v3"
    stage_a_checkpoint_override: Optional[str] = None

    stage_a_lr: float = 1e-3
    stage_a2_lr_factor: float = 0.05
    stage_a_weight_decay: float = 1e-4
    stage_b_lr: float = 5e-4
    stage_b_weight_decay: float = 1e-4
    stage_b_head_gate_warmup_epochs: int = 0
    stage_b_gate_lr_multiplier: float = 1.0
    stage_b_expert_lr_multiplier: float = 1.0
    stage_b_shared_embedding_lr_multiplier: float = 1.0
    stage_b_l2_sp_weight: float = 0.0
    stage_b_shared_l2_sp_weight: float = 0.0
    stage_b_l2_sp_groups: Tuple[str, ...] = (
        "ip",
        "tcp_core",
        "tcp_options",
        "tls_record",
        "tls_handshake",
    )
    stage_b_route_anchor_weight: float = 0.0
    stage_b_route_anchor_tolerance: float = 0.05
    stage_b_record_group_drift_every_n_epochs: int = 5

    temperature: float = 0.2
    lambda_inst: float = 1.0
    lambda_layer: float = 0.2
    enable_layer_consistency: bool = True
    layer_consistency_mode: str = "flow_presence"
    layer_min_valid_flows: int = 2
    stage_a_layer_pairs: Optional[Tuple[Any, ...]] = None
    enable_stage_diagnostics: bool = False
    gradient_diagnostics_every_n_epochs: int = 5
    gradient_diagnostics_batches: int = 1
    enable_tcp_anchor_telemetry: bool = False
    tcp_anchor_stage_a_weight: float = 0.0
    tcp_anchor_stage_b_weight: float = 0.0
    tcp_anchor_loss_mode: str = "ratio"
    tcp_anchor_telemetry_mode: str = "full"
    tcp_anchor_stage_a_start_epoch: int = 1
    tcp_anchor_stage_b_start_epoch: int = 1
    tcp_anchor_stage_a_warmup_epochs: int = 1
    tcp_anchor_stage_b_warmup_epochs: int = 1
    tcp_anchor_position_bin_edges: Tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0)
    tcp_anchor_record_budgets: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    tcp_anchor_handshake_budgets: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    tcp_anchor_total_budgets: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    tcp_anchor_total_weight: float = 1.0
    ssl_mask_semantics: str = "zero_legacy"
    mask_ratio: float = 0.3
    enable_sink_edge_drop: bool = True
    sink_drop_prob: float = 0.10
    flow_pool_mode: str = "max"

    enable_three_phase_warmup: bool = True
    warmup_epochs_self: int = 10
    warmup_epochs_proj: int = 1
    joint_distill_epochs: int = 80
    self_use_layer_loss: bool = False
    phase3_student_init_mode: str = "full_channel_projection"
    enable_embedding_distill_phase3: bool = False
    phase3_stage_a_epochs: Optional[int] = None
    phase3_head_gate_warmup_epochs: Optional[int] = None
    phase3_stage_b_lr: Optional[float] = None
    phase3_kd_alpha: float = 0.0
    phase3_kd_temperature: float = 2.0
    counter_mode: str = "legacy_raw"
    numerical_mode: str = "legacy_bn"
    ptg_root_mode: str = "legacy_global_root"
    sink_in_readout: bool = True
    enforce_physical_only_batch: bool = False
    optimizer_no_decay_gates: bool = False
    field_gate_entropy_weight: float = 0.0
    ngi_salience_mode: str = "legacy_all_sigmoid"
    ngi_temperature: float = 0.2
    router_z_weight: float = 0.0
    router_floor_weight: float = 0.0
    router_floor_tau: float = 0.25
    flow_readout_mode: str = "legacy_mean_logits"
    prune_unused_field_embedders: bool = False
    flow_loss_mode: str = "ce"
    focal_gamma: float = 1.5
    informative_packet_aux_weight: float = 0.0
    lambda_emb_stage_a: float = 0.3
    lambda_emb_stage_a3: float = 0.3
    lambda_emb_stage_b: float = 0.05

    enable_flow_centric_batching: bool = True
    flow_micro_packets_per_flow: int = 32
    flow_macro_flows_per_batch: int = 32
    enable_dynamic_flow_working_set: bool = False
    target_packets_per_device_batch: int = 1024
    target_effective_flows_per_update: int = 32
    min_physical_flows_per_batch: int = 2
    stage_a_training_precision: str = "fp32"
    stage_a_optimizer_impl: str = "adamw"
    stage_a_concat_ssl_views: bool = False
    stage_a_concat_compact_dispatch: bool = False
    stage_a_telemetry_every_n_epochs: int = 5
    stage_a_telemetry_batches_per_epoch: int = 1
    stage_a_empty_cache_every_n_epochs: int = 1
    stage_a_checkpoint_every_n_epochs: int = 5
    stage_a_keep_recent_checkpoints: int = 2
    stage_a_resume_checkpoint_path: Optional[str] = None
    stage_a_memory_guard_enabled: bool = True
    stage_a_reserved_memory_limit_ratio: float = 0.80
    stage_a_allocated_memory_limit_ratio: float = 0.70
    stage_a_memory_growth_warmup_steps: int = 128
    stage_a_memory_growth_window_steps: int = 256
    stage_a_max_allocated_growth_bytes: int = 256 * 1024 * 1024
    stage_a_max_reserved_growth_bytes: int = 1024 * 1024 * 1024
    stage_a_post_cleanup_reserved_limit_bytes: int = 1024 * 1024 * 1024
    stage_a_heartbeat_every_n_steps: int = 10
    stage_a_batch_stall_factor: float = 10.0
    stage_a_minimum_stall_seconds: float = 30.0
    stage_a_profile_warmup_steps: int = 0
    stage_a_profile_measured_steps: int = 0
    stage_b_profile_warmup_steps: int = 0
    stage_b_profile_measured_steps: int = 0
    stage_a_augmentation_copy_mode: str = "full"
    compact_grouped_dispatch: bool = False
    drop_last_train_flow_batch: bool = False

    drop_field_names: Tuple[str, ...] = DEFAULT_DROP_FIELD_NAMES

    path_score_formula: str = "gate_ngi_over_flops"
    score_alpha: float = 1.0
    score_beta: float = 1.0
    score_gamma: float = 1.0
    top_m_list: Tuple[int, ...] = (2, 3, 4, 5)

    lite_phase_mode: str = "joint_kd"  # joint_kd | path_pruning_old | both
    lite_joint_d_lite_values: Tuple[int, ...] = (20,)
    lite_joint_lambda_emb_values: Tuple[float, ...] = (0.0,)
    lite_variant_name_map: Dict[int, str] = None
    lite_joint_student_init_mode: str = "distilled_channel_projection"
    lite_joint_normalize_embeddings: bool = False
    lite_joint_l1_mode: str = "head_only"
    lite_joint_l1_epochs: int = 3
    lite_joint_l1_lr: float = 5e-4
    lite_joint_l1_use_logits_kd: bool = False
    lite_joint_l1_kd_alpha: float = 0.10
    lite_joint_l2_epochs: int = 100
    lite_joint_l2_lr: float = 2e-4
    lite_joint_kd_alpha: float = 0.10
    lite_joint_kd_temperature: float = 2.0
    lite_joint_weight_decay: float = 1e-4
    lite_select_mode: str = "fixed_config"  # fixed_config | best_f1
    fixed_lite_d_lite: int = 20
    fixed_lite_lambda_emb: float = 0.0

    lite_epochs: int = 30
    lite_lr: float = 5e-4
    lite_weight_decay: float = 1e-4
    kd_alpha: float = 0.2
    kd_temperature: float = 2.0
    # Lite head width controls (smaller => fewer params/flops)
    lite_gate_hidden_divisor: int = 4
    lite_agg_expand_ratio: float = 1.0
    seed: int = 42


USER_SETTINGS: Dict[str, Any] = {
    "dataset_name": GLOBAL_DATASET_NAME,
    "root_path": GLOBAL_ROOT_PATH,
    "config_path": GLOBAL_CONFIG_PATH,
    "dataset_backend": "csv",
    "model_ready_cache_path": None,
    "model_ready_cache_root": None,
    "model_ready_cache_policy": "require",
    "packet_selection_policy": "first_n",
    "model_ready_num_workers": None,
    "model_ready_static_batch_cache_size": 4,
    "model_ready_share_memory": True,
    "output_root": GLOBAL_OUTPUT_ROOT,
    "resume_run_dir": GLOBAL_RESUME_RUN_DIR,
    # Optional: reuse existing full teacher ckpts (phase0 can be skipped).
    "phase0_full_ckpt_path": GLOBAL_PHASE0_FULL_CKPT,
    "phase0_full_stage_a_ckpt_path": GLOBAL_PHASE0_FULL_STAGE_A_CKPT,
    "phase0_ngi_csv_path": GLOBAL_PHASE0_NGI_CSV,
    # Optional: reuse existing PTG-d spec (phase2 can be skipped).
    "phase2_ptgd_spec_path": GLOBAL_PHASE2_PTGD_SPEC,
    # Optional: reuse existing distilled ckpt (phase3 can be skipped).
    "phase3_distilled_ckpt_path": GLOBAL_PHASE3_DISTILLED_CKPT, 
    "phase0_name": "phase0_full",
    "phase3_name": "phase3_distilled",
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
    "eval_every_n_epochs": 1,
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
    "stage_a_layer_pairs": None,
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
    "enable_three_phase_warmup": True,
    "warmup_epochs_self": 10,
    "warmup_epochs_proj": 1,
    "joint_distill_epochs": 80,
    "self_use_layer_loss": False,
    "phase3_student_init_mode": "full_channel_projection",
    "enable_embedding_distill_phase3": False,
    "phase3_stage_a_epochs": 0,
    "phase3_head_gate_warmup_epochs": 0,
    "phase3_stage_b_lr": None,
    "phase3_kd_alpha": 0.0,
    "phase3_kd_temperature": 2.0,
    "enable_flow_centric_batching": True,
    "flow_micro_packets_per_flow": 32,
    "flow_macro_flows_per_batch": 32,
    "enable_dynamic_flow_working_set": False,
    "target_packets_per_device_batch": 1024,
    "target_effective_flows_per_update": 32,
    "min_physical_flows_per_batch": 2,
    "stage_a_training_precision": "fp32",
    "stage_a_optimizer_impl": "adamw",
    "stage_a_concat_ssl_views": False,
    "stage_a_concat_compact_dispatch": False,
    "stage_a_telemetry_every_n_epochs": 5,
    "stage_a_telemetry_batches_per_epoch": 1,
    "stage_a_empty_cache_every_n_epochs": 1,
    "stage_a_checkpoint_every_n_epochs": 5,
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
    "stage_a_profile_warmup_steps": 0,
    "stage_a_profile_measured_steps": 0,
    "stage_b_profile_warmup_steps": 0,
    "stage_b_profile_measured_steps": 0,
    "stage_a_augmentation_copy_mode": "full",
    "compact_grouped_dispatch": False,
    "drop_last_train_flow_batch": False,
    "drop_field_names": list(DEFAULT_DROP_FIELD_NAMES),
    "path_score_formula": "gate_ngi_over_flops",
    "score_alpha": 1.0,
    "score_beta": 1.0,
    "score_gamma": 1.0,
    "top_m_list": [2, 3, 4, 5],
    "lite_phase_mode": "joint_kd",
    "lite_joint_d_lite_values": [16, 20, 28],
    "lite_joint_lambda_emb_values": [0.05],
    "lite_variant_name_map": {
        16: "Lite-Tiny",
        20: "Lite-Balanced",
        28: "Lite-Performance",
    },
    "lite_joint_student_init_mode": "distilled_channel_projection",
    "lite_joint_normalize_embeddings": False,
    "lite_joint_l1_mode": "head_only",
    "lite_joint_l1_epochs": 3,
    "lite_joint_l1_lr": 5e-4,
    "lite_joint_l1_use_logits_kd": False,
    "lite_joint_l1_kd_alpha": 0.1,
    "lite_joint_l2_epochs": 100,
    "lite_joint_l2_lr": 2e-4,
    "lite_joint_kd_alpha": 0.2,
    "lite_joint_kd_temperature": 2.0,
    "lite_joint_weight_decay": 1e-4,
    "lite_select_mode": "fixed_config",
    "fixed_lite_d_lite": 20,
    "fixed_lite_lambda_emb": 0.05,
    "lite_epochs": 30,
    "lite_lr": 5e-4,
    "lite_weight_decay": 1e-4,
    "kd_alpha": 0.2,
    "kd_temperature": 2.0,
    "lite_gate_hidden_divisor": 8,
    "lite_agg_expand_ratio": 0.5,
    "seed": 42,
}


def release_memory(tag: str = "") -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tag:
        print(f"[mem] released: {tag}")


def safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    return float(a) / float(b)


def maybe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def configured_drop_fields(drop_field_names: Tuple[str, ...]) -> List[str]:
    return [str(x).strip() for x in drop_field_names if str(x).strip()]


def drop_configured_fields_from_dataframe(
    df: pd.DataFrame,
    drop_field_names: Tuple[str, ...],
) -> Tuple[pd.DataFrame, List[str]]:
    """Remove blocked fields before graph construction/NGI so they cannot leak as PTG nodes."""
    if df is None or df.empty:
        return df, []
    protected = {"label", "label_id", "flow_id"}
    requested = configured_drop_fields(drop_field_names)
    drop_cols = [c for c in requested if c in df.columns and c not in protected]
    if not drop_cols:
        return df, []
    return df.drop(columns=drop_cols), drop_cols


def validate_optional_artifact(path: Optional[Path], description: str, must_exist: bool) -> Optional[Path]:
    if path is None:
        return None
    if path.exists():
        return path
    if must_exist:
        raise FileNotFoundError(f"{description} was configured but does not exist: {path}")
    print(f"[warn] ignoring missing {description}: {path}")
    return None


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.detach().cpu().item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def build_cfg(settings: Dict[str, Any]) -> E2EConfig:
    cfg = E2EConfig()
    for k, v in settings.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    if isinstance(cfg.enabled_layers, list):
        cfg.enabled_layers = tuple(cfg.enabled_layers)
    if isinstance(cfg.drop_field_names, list):
        cfg.drop_field_names = tuple(cfg.drop_field_names)
    if isinstance(cfg.include_field_names, list):
        cfg.include_field_names = tuple(str(x) for x in cfg.include_field_names)
    if isinstance(cfg.include_label_names, list):
        cfg.include_label_names = tuple(str(x) for x in cfg.include_label_names)
    if isinstance(cfg.stage_b_l2_sp_groups, list):
        cfg.stage_b_l2_sp_groups = tuple(str(x) for x in cfg.stage_b_l2_sp_groups)
    if isinstance(cfg.top_m_list, list):
        cfg.top_m_list = tuple(int(x) for x in cfg.top_m_list)
    for name in (
        "tcp_anchor_position_bin_edges",
        "tcp_anchor_record_budgets",
        "tcp_anchor_handshake_budgets",
        "tcp_anchor_total_budgets",
    ):
        value = getattr(cfg, name)
        if isinstance(value, list):
            setattr(cfg, name, tuple(float(item) for item in value))
    if isinstance(cfg.lite_joint_d_lite_values, list):
        cfg.lite_joint_d_lite_values = tuple(int(x) for x in cfg.lite_joint_d_lite_values)
    if isinstance(cfg.lite_joint_lambda_emb_values, list):
        cfg.lite_joint_lambda_emb_values = tuple(float(x) for x in cfg.lite_joint_lambda_emb_values)
    if cfg.lite_variant_name_map is None:
        cfg.lite_variant_name_map = {16: "Lite-Tiny", 20: "Lite-Balanced", 28: "Lite-Performance"}
    else:
        cfg.lite_variant_name_map = {int(k): str(v) for k, v in dict(cfg.lite_variant_name_map).items()}
    valid_lite_modes = {"joint_kd", "path_pruning_old", "both"}
    if cfg.lite_phase_mode not in valid_lite_modes:
        raise ValueError(f"Unsupported lite_phase_mode={cfg.lite_phase_mode}; expected one of {sorted(valid_lite_modes)}")
    valid_l1_modes = {"none", "head_only", "full"}
    if cfg.lite_joint_l1_mode not in valid_l1_modes:
        raise ValueError(f"Unsupported lite_joint_l1_mode={cfg.lite_joint_l1_mode}; expected one of {sorted(valid_l1_modes)}")
    valid_init_modes = {"random", "distilled_channel_projection"}
    if cfg.lite_joint_student_init_mode not in valid_init_modes:
        raise ValueError(
            f"Unsupported lite_joint_student_init_mode={cfg.lite_joint_student_init_mode}; "
            f"expected one of {sorted(valid_init_modes)}"
        )
    valid_phase3_init_modes = {"random", "direct", "full_channel_projection"}
    if cfg.phase3_student_init_mode not in valid_phase3_init_modes:
        raise ValueError(
            f"Unsupported phase3_student_init_mode={cfg.phase3_student_init_mode}; "
            f"expected one of {sorted(valid_phase3_init_modes)}"
        )
    valid_stage_a_selection = {"fixed_last", "legacy_val_f1"}
    if cfg.stage_a_selection_policy not in valid_stage_a_selection:
        raise ValueError(
            f"Unsupported stage_a_selection_policy={cfg.stage_a_selection_policy}; "
            f"expected one of {sorted(valid_stage_a_selection)}"
        )
    valid_layer_modes = {"off", "packet_legacy", "flow_presence"}
    if cfg.layer_consistency_mode not in valid_layer_modes:
        raise ValueError(
            f"Unsupported layer_consistency_mode={cfg.layer_consistency_mode}; "
            f"expected one of {sorted(valid_layer_modes)}"
        )
    if int(cfg.layer_min_valid_flows) < 2:
        raise ValueError("layer_min_valid_flows must be at least 2")
    if cfg.stage_a_layer_pairs is not None:
        cfg.stage_a_layer_pairs = tuple(cfg.stage_a_layer_pairs)
        resolve_layer_consistency_pairs(
            cfg.stage_a_layer_pairs,
            legacy_weight=cfg.lambda_layer,
            legacy_min_valid_flows=cfg.layer_min_valid_flows,
        )
    if int(cfg.gradient_diagnostics_every_n_epochs) < 1:
        raise ValueError("gradient_diagnostics_every_n_epochs must be at least 1")
    if int(cfg.gradient_diagnostics_batches) < 0:
        raise ValueError("gradient_diagnostics_batches must be non-negative")
    cfg.stage_b_l2_sp_groups = validate_stage_b_finetune_config(
        epochs=cfg.stage_b_epochs,
        head_gate_warmup_epochs=cfg.stage_b_head_gate_warmup_epochs,
        gate_lr_multiplier=cfg.stage_b_gate_lr_multiplier,
        expert_lr_multiplier=cfg.stage_b_expert_lr_multiplier,
        shared_embedding_lr_multiplier=cfg.stage_b_shared_embedding_lr_multiplier,
        l2_sp_weight=cfg.stage_b_l2_sp_weight,
        shared_l2_sp_weight=cfg.stage_b_shared_l2_sp_weight,
        l2_sp_groups=cfg.stage_b_l2_sp_groups,
        route_anchor_weight=cfg.stage_b_route_anchor_weight,
        route_anchor_tolerance=cfg.stage_b_route_anchor_tolerance,
        record_group_drift_every_n_epochs=(
            cfg.stage_b_record_group_drift_every_n_epochs
        ),
    )
    anchor_edges = tuple(float(value) for value in cfg.tcp_anchor_position_bin_edges)
    if (
        len(anchor_edges) < 2
        or anchor_edges[0] != 0.0
        or anchor_edges[-1] != 1.0
        or any(not np.isfinite(value) for value in anchor_edges)
        or any(right <= left for left, right in zip(anchor_edges, anchor_edges[1:]))
    ):
        raise ValueError(
            "tcp_anchor_position_bin_edges must be finite, strictly increasing, and span [0, 1]"
        )
    num_anchor_bins = len(anchor_edges) - 1
    for name in (
        "tcp_anchor_record_budgets",
        "tcp_anchor_handshake_budgets",
        "tcp_anchor_total_budgets",
    ):
        values = tuple(float(value) for value in getattr(cfg, name))
        if len(values) != num_anchor_bins:
            raise ValueError(f"{name} must contain exactly {num_anchor_bins} values")
        if any(not np.isfinite(value) or value < 0.0 for value in values):
            raise ValueError(f"{name} values must be finite and non-negative")
    for name in (
        "tcp_anchor_stage_a_weight",
        "tcp_anchor_stage_b_weight",
        "tcp_anchor_total_weight",
    ):
        value = float(getattr(cfg, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if cfg.tcp_anchor_loss_mode not in {"ratio", "bounded_share"}:
        raise ValueError("tcp_anchor_loss_mode must be ratio or bounded_share")
    if cfg.tcp_anchor_telemetry_mode not in {"summary", "full"}:
        raise ValueError("tcp_anchor_telemetry_mode must be summary or full")
    for name in (
        "tcp_anchor_stage_a_start_epoch",
        "tcp_anchor_stage_b_start_epoch",
        "tcp_anchor_stage_a_warmup_epochs",
        "tcp_anchor_stage_b_warmup_epochs",
    ):
        if int(getattr(cfg, name)) < 1:
            raise ValueError(f"{name} must be at least 1")
    if cfg.ssl_mask_semantics not in {"zero_legacy", "explicit_token"}:
        raise ValueError(
            f"Unsupported ssl_mask_semantics={cfg.ssl_mask_semantics}; "
            "expected zero_legacy or explicit_token"
        )
    if not str(cfg.ssl_objective_version).strip():
        raise ValueError("ssl_objective_version must be non-empty")
    invalid_widths = sorted({int(x) for x in cfg.lite_joint_d_lite_values if int(x) <= 0 or int(x) > int(cfg.student_hidden_dim)})
    if invalid_widths:
        raise ValueError(f"Lite widths must be within [1, {cfg.student_hidden_dim}], got {invalid_widths}")
    return cfg


def get_lite_variant_name(cfg: E2EConfig, d_lite: Optional[int]) -> Optional[str]:
    if d_lite is None:
        return None
    d = int(d_lite)
    if cfg.lite_variant_name_map:
        return cfg.lite_variant_name_map.get(d, f"Lite-d{d}")
    return f"Lite-d{d}"


def build_ssl_run_cfg(cfg: E2EConfig, enable_embedding_distill: bool) -> RunConfig:
    return RunConfig(
        dataset_name=cfg.dataset_name,
        root_path=cfg.root_path,
        config_path=cfg.config_path,
        vocab_path_override=cfg.vocab_path_override,
        include_field_names=cfg.include_field_names,
        include_label_names=cfg.include_label_names,
        dataset_backend=cfg.dataset_backend,
        model_ready_cache_path=cfg.model_ready_cache_path,
        model_ready_cache_root=cfg.model_ready_cache_root,
        model_ready_cache_policy=cfg.model_ready_cache_policy,
        packet_selection_policy=cfg.packet_selection_policy,
        model_ready_num_workers=cfg.model_ready_num_workers,
        model_ready_static_batch_cache_size=cfg.model_ready_static_batch_cache_size,
        model_ready_share_memory=cfg.model_ready_share_memory,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.persistent_workers,
        prefetch_factor=cfg.prefetch_factor,
        teacher_hidden_dim=cfg.teacher_hidden_dim,
        student_hidden_dim=cfg.student_hidden_dim,
        student_init_mode="random",
        init_student_metadata_path=None,
        stage_a_checkpoint_override=cfg.stage_a_checkpoint_override,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        stage_a_epochs=cfg.stage_a_epochs,
        stage_b_epochs=cfg.stage_b_epochs,
        eval_every_n_epochs=cfg.eval_every_n_epochs,
        stage_a_selection_policy=cfg.stage_a_selection_policy,
        ssl_objective_version=cfg.ssl_objective_version,
        stage_a_lr=cfg.stage_a_lr,
        stage_a2_lr_factor=cfg.stage_a2_lr_factor,
        stage_a_weight_decay=cfg.stage_a_weight_decay,
        stage_b_lr=cfg.stage_b_lr,
        stage_b_weight_decay=cfg.stage_b_weight_decay,
        stage_b_head_gate_warmup_epochs=cfg.stage_b_head_gate_warmup_epochs,
        stage_b_gate_lr_multiplier=cfg.stage_b_gate_lr_multiplier,
        stage_b_expert_lr_multiplier=cfg.stage_b_expert_lr_multiplier,
        stage_b_shared_embedding_lr_multiplier=cfg.stage_b_shared_embedding_lr_multiplier,
        stage_b_l2_sp_weight=cfg.stage_b_l2_sp_weight,
        stage_b_shared_l2_sp_weight=cfg.stage_b_shared_l2_sp_weight,
        stage_b_l2_sp_groups=cfg.stage_b_l2_sp_groups,
        stage_b_route_anchor_weight=cfg.stage_b_route_anchor_weight,
        stage_b_route_anchor_tolerance=cfg.stage_b_route_anchor_tolerance,
        stage_b_record_group_drift_every_n_epochs=(
            cfg.stage_b_record_group_drift_every_n_epochs
        ),
        temperature=cfg.temperature,
        lambda_inst=cfg.lambda_inst,
        lambda_layer=cfg.lambda_layer,
        enable_layer_consistency=cfg.enable_layer_consistency,
        layer_consistency_mode=cfg.layer_consistency_mode,
        layer_min_valid_flows=cfg.layer_min_valid_flows,
        stage_a_layer_pairs=cfg.stage_a_layer_pairs,
        enable_stage_diagnostics=cfg.enable_stage_diagnostics,
        gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
        gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
        enable_tcp_anchor_telemetry=cfg.enable_tcp_anchor_telemetry,
        tcp_anchor_stage_a_weight=cfg.tcp_anchor_stage_a_weight,
        tcp_anchor_stage_b_weight=cfg.tcp_anchor_stage_b_weight,
        tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
        tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
        tcp_anchor_stage_a_start_epoch=cfg.tcp_anchor_stage_a_start_epoch,
        tcp_anchor_stage_b_start_epoch=cfg.tcp_anchor_stage_b_start_epoch,
        tcp_anchor_stage_a_warmup_epochs=cfg.tcp_anchor_stage_a_warmup_epochs,
        tcp_anchor_stage_b_warmup_epochs=cfg.tcp_anchor_stage_b_warmup_epochs,
        tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
        tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
        tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
        tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
        tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        mask_ratio=cfg.mask_ratio,
        enable_sink_edge_drop=cfg.enable_sink_edge_drop,
        sink_drop_prob=cfg.sink_drop_prob,
        flow_pool_mode=cfg.flow_pool_mode,
        counter_mode=cfg.counter_mode,
        numerical_mode=cfg.numerical_mode,
        ptg_root_mode=cfg.ptg_root_mode,
        sink_in_readout=cfg.sink_in_readout,
        enforce_physical_only_batch=cfg.enforce_physical_only_batch,
        optimizer_no_decay_gates=cfg.optimizer_no_decay_gates,
        field_gate_entropy_weight=cfg.field_gate_entropy_weight,
        ngi_salience_mode=cfg.ngi_salience_mode,
        ngi_temperature=cfg.ngi_temperature,
        router_z_weight=cfg.router_z_weight,
        router_floor_weight=cfg.router_floor_weight,
        router_floor_tau=cfg.router_floor_tau,
        flow_readout_mode=cfg.flow_readout_mode,
        prune_unused_field_embedders=cfg.prune_unused_field_embedders,
        flow_loss_mode=cfg.flow_loss_mode,
        focal_gamma=cfg.focal_gamma,
        informative_packet_aux_weight=cfg.informative_packet_aux_weight,
        enable_embedding_distill=enable_embedding_distill,
        lambda_emb_stage_a=cfg.lambda_emb_stage_a,
        lambda_emb_stage_a3=cfg.lambda_emb_stage_a3,
        lambda_emb_stage_b=cfg.lambda_emb_stage_b,
        enable_three_phase_warmup=cfg.enable_three_phase_warmup,
        warmup_epochs_self=cfg.warmup_epochs_self,
        warmup_epochs_proj=cfg.warmup_epochs_proj,
        joint_distill_epochs=cfg.joint_distill_epochs,
        self_use_layer_loss=cfg.self_use_layer_loss,
        enable_flow_centric_batching=cfg.enable_flow_centric_batching,
        flow_micro_packets_per_flow=cfg.flow_micro_packets_per_flow,
        flow_macro_flows_per_batch=cfg.flow_macro_flows_per_batch,
        enable_dynamic_flow_working_set=cfg.enable_dynamic_flow_working_set,
        target_packets_per_device_batch=cfg.target_packets_per_device_batch,
        target_effective_flows_per_update=cfg.target_effective_flows_per_update,
        min_physical_flows_per_batch=cfg.min_physical_flows_per_batch,
        stage_a_training_precision=cfg.stage_a_training_precision,
        stage_a_optimizer_impl=cfg.stage_a_optimizer_impl,
        stage_a_concat_ssl_views=cfg.stage_a_concat_ssl_views,
        stage_a_concat_compact_dispatch=cfg.stage_a_concat_compact_dispatch,
        stage_a_telemetry_every_n_epochs=cfg.stage_a_telemetry_every_n_epochs,
        stage_a_telemetry_batches_per_epoch=cfg.stage_a_telemetry_batches_per_epoch,
        stage_a_empty_cache_every_n_epochs=cfg.stage_a_empty_cache_every_n_epochs,
        stage_a_checkpoint_every_n_epochs=cfg.stage_a_checkpoint_every_n_epochs,
        stage_a_keep_recent_checkpoints=cfg.stage_a_keep_recent_checkpoints,
        stage_a_resume_checkpoint_path=cfg.stage_a_resume_checkpoint_path,
        stage_a_memory_guard_enabled=cfg.stage_a_memory_guard_enabled,
        stage_a_reserved_memory_limit_ratio=cfg.stage_a_reserved_memory_limit_ratio,
        stage_a_allocated_memory_limit_ratio=cfg.stage_a_allocated_memory_limit_ratio,
        stage_a_memory_growth_warmup_steps=cfg.stage_a_memory_growth_warmup_steps,
        stage_a_memory_growth_window_steps=cfg.stage_a_memory_growth_window_steps,
        stage_a_max_allocated_growth_bytes=cfg.stage_a_max_allocated_growth_bytes,
        stage_a_max_reserved_growth_bytes=cfg.stage_a_max_reserved_growth_bytes,
        stage_a_post_cleanup_reserved_limit_bytes=cfg.stage_a_post_cleanup_reserved_limit_bytes,
        stage_a_heartbeat_every_n_steps=cfg.stage_a_heartbeat_every_n_steps,
        stage_a_batch_stall_factor=cfg.stage_a_batch_stall_factor,
        stage_a_minimum_stall_seconds=cfg.stage_a_minimum_stall_seconds,
        stage_a_profile_warmup_steps=cfg.stage_a_profile_warmup_steps,
        stage_a_profile_measured_steps=cfg.stage_a_profile_measured_steps,
        stage_b_profile_warmup_steps=cfg.stage_b_profile_warmup_steps,
        stage_b_profile_measured_steps=cfg.stage_b_profile_measured_steps,
        stage_a_augmentation_copy_mode=cfg.stage_a_augmentation_copy_mode,
        compact_grouped_dispatch=cfg.compact_grouped_dispatch,
        drop_last_train_flow_batch=cfg.drop_last_train_flow_batch,
        enabled_layers=cfg.enabled_layers,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
        enable_virtual_sink=True,
        virtual_sink_name=cfg.sink_name,
        drop_field_names=cfg.drop_field_names,
        data_quality_audit_path=cfg.data_quality_audit_path,
        require_data_quality_audit=cfg.require_data_quality_audit,
        require_clean_worktree=cfg.require_clean_worktree,
        seed=cfg.seed,
    )


def resolve_phase3_stage_a_epochs(cfg: E2EConfig) -> int:
    """Resolve Phase-3 Stage-A epochs without washing out projected teacher weights.

    When PTT-Distilled is initialized from PTT-Full's supervised Stage-B checkpoint
    (`full_channel_projection` or `direct`) without teacher embedding anchoring
    (`enable_embedding_distill_phase3=False`), running unanchored unsupervised SSL
    overwrites the projected parameters and contradicts Eq. (26)-(27) of the paper.
    """
    if cfg.phase3_stage_a_epochs is not None:
        epochs = int(cfg.phase3_stage_a_epochs)
        if epochs < 0:
            raise ValueError(f"phase3_stage_a_epochs must be >= 0, got {epochs}")
        return epochs
    if (
        str(cfg.phase3_student_init_mode) in {"full_channel_projection", "direct"}
        and not bool(cfg.enable_embedding_distill_phase3)
    ):
        return 0
    return int(cfg.stage_a_epochs)


def build_phase3_ssl_run_cfg(cfg: E2EConfig, phase3_dir: Path) -> RunConfig:
    """Build Phase-3 (`PTT-Distilled`) RunConfig with dedicated adaptation settings."""
    run_cfg = build_ssl_run_cfg(
        cfg,
        enable_embedding_distill=bool(cfg.enable_embedding_distill_phase3),
    )
    run_cfg.student_init_mode = str(cfg.phase3_student_init_mode)
    run_cfg.stage_a_checkpoint_override = None
    run_cfg.init_student_metadata_path = str(
        phase3_dir / "student_init_projection_metadata.json"
    )
    run_cfg.stage_a_epochs = resolve_phase3_stage_a_epochs(cfg)
    if cfg.phase3_head_gate_warmup_epochs is not None:
        run_cfg.stage_b_head_gate_warmup_epochs = int(cfg.phase3_head_gate_warmup_epochs)
    if cfg.phase3_stage_b_lr is not None:
        run_cfg.stage_b_lr = float(cfg.phase3_stage_b_lr)
    run_cfg.stage_b_kd_alpha = float(cfg.phase3_kd_alpha)
    run_cfg.stage_b_kd_temperature = float(cfg.phase3_kd_temperature)
    return run_cfg


def ensure_run_root(cfg: E2EConfig) -> Path:
    if cfg.resume_run_dir:
        root = Path(cfg.resume_run_dir)
    else:
        root = Path(cfg.output_root) / cfg.dataset_name / "ngi_e2e_full_pipeline" / datetime.now().strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_parent_map(ptree: Dict[str, List[str]]) -> Dict[str, Set[str]]:
    parent_map: Dict[str, Set[str]] = {}
    for p, children in ptree.items():
        for c in children:
            parent_map.setdefault(c, set()).add(p)
    return parent_map


def collect_ancestors(node: str, parent_map: Dict[str, Set[str]]) -> Set[str]:
    out: Set[str] = set()
    stack = [node]
    seen: Set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for par in parent_map.get(cur, set()):
            if par not in out:
                out.add(par)
                stack.append(par)
    return out


def build_expert_definitions(
    csv_fields: Set[str],
    physical_fields: Set[str],
    enabled_layers: Tuple[str, ...],
    use_ip_address: bool,
    use_mac_address: bool,
    use_port: bool,
) -> Dict[str, Set[str]]:
    eligible = set(physical_fields)
    eth_fields = {f for f in eligible if f.startswith("eth.")}
    ip_fields = {f for f in eligible if f.startswith("ip.")}
    tcp_core_fields = {f for f in eligible if f.startswith("tcp.") and "options" not in f}
    if not use_mac_address:
        eth_fields = eth_fields - {"eth.src", "eth.dst"}
    if not use_ip_address:
        ip_fields = ip_fields - {"ip.src", "ip.dst"}
    if not use_port:
        tcp_core_fields = tcp_core_fields - {"tcp.srcport", "tcp.dstport"}
    expert_defs = {
        "eth": eth_fields,
        "ip": ip_fields,
        "tcp_core": tcp_core_fields,
        "tcp_options": {f for f in eligible if f.startswith("tcp.options.")},
        "tls_record": {f for f in eligible if f.startswith("tls.record.")},
        "tls_handshake": {f for f in eligible if f.startswith("tls.handshake.")},
        "tls_x509": {f for f in eligible if f.startswith("tls.x509")},
    }
    layer_to_experts = {
        "eth": ["eth"],
        "ip": ["ip"],
        "tcp": ["tcp_core", "tcp_options"],
        "tls": ["tls_record", "tls_handshake", "tls_x509"],
    }
    enabled = set()
    for l in enabled_layers:
        enabled.update(layer_to_experts.get(l, []))
    expert_defs = {k: v for k, v in expert_defs.items() if k in enabled}
    return {k: set(v).intersection(csv_fields) for k, v in expert_defs.items()}


def select_topk_fields_with_fallback(
    ngi_subset: pd.DataFrame,
    real_nodes_full: List[str],
    topk: int,
) -> Tuple[List[str], str]:
    """Select Top-K fields robustly, falling back to all/remaining schema fields.

    If K is larger than the number of available real fields, keep every available
    non-dropped field for that expert. If NGI contains fewer than K scored fields,
    fill the budget with deterministic schema-order fields.
    """
    real_nodes = sorted(str(x) for x in real_nodes_full)
    if not real_nodes:
        return [], "empty_expert"
    k = int(topk)
    if k <= 0:
        return [], "topk_non_positive"
    if k >= len(real_nodes):
        return real_nodes, "topk_ge_available_fields"

    ranked: List[str] = []
    if not ngi_subset.empty and "feature_name" in ngi_subset.columns:
        ranked = [
            str(x)
            for x in ngi_subset["feature_name"].astype(str).tolist()
            if str(x) in set(real_nodes)
        ]
    seen = set()
    selected: List[str] = []
    for field in ranked:
        if field in seen:
            continue
        selected.append(field)
        seen.add(field)
        if len(selected) >= k:
            return selected, "ngi_topk"

    for field in real_nodes:
        if field in seen:
            continue
        selected.append(field)
        seen.add(field)
        if len(selected) >= k:
            return selected, "ngi_partial_filled_by_schema"
    return selected, "ngi_partial_filled_all_available"


def build_ptgd_from_ngi(cfg: E2EConfig, ngi_csv_path: Path, out_dir: Path) -> Tuple[Path, Path]:
    effective_fields, dropped_columns = resolve_available_schema_fields(cfg)
    blocked_fields = set(configured_drop_fields(cfg.drop_field_names))
    csv_fields = set(effective_fields).difference(blocked_fields)
    with open(cfg.config_path, "r", encoding="utf-8") as f:
        emb_cfg = yaml.safe_load(f).get("field_embedding_config", {})
    physical_fields = set(emb_cfg.keys()).intersection(csv_fields).difference(blocked_fields)
    expert_defs = build_expert_definitions(
        csv_fields=csv_fields,
        physical_fields=physical_fields,
        enabled_layers=cfg.enabled_layers,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
    )

    ngi = pd.read_csv(ngi_csv_path)
    if "feature_name" in ngi.columns:
        ngi = ngi[~ngi["feature_name"].astype(str).isin(blocked_fields)].copy()
    out_graphs: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    for expert_name, expert_fields in expert_defs.items():
        real_nodes_full = sorted(list(set(expert_fields).intersection(physical_fields)))
        if not real_nodes_full:
            continue
        ptree_full = compile_expert_ptg_hierarchy(
            real_nodes_full,
            backbone_mode="expert_local",
            ptg_root_mode=cfg.ptg_root_mode,
        )
        sub = ngi[ngi["expert_name"] == expert_name].copy()
        sub = sub[sub["feature_name"].isin(real_nodes_full)].sort_values("importance_score", ascending=False)
        topk_fields, selection_mode = select_topk_fields_with_fallback(
            sub,
            real_nodes_full,
            int(cfg.topk_per_expert),
        )

        keep_nodes = set(topk_fields)
        if cfg.plusk_backbone_ancestors:
            parent_map = build_parent_map(ptree_full)
            for f in topk_fields:
                keep_nodes.update(collect_ancestors(f, parent_map))
        keep_nodes.discard("statistics")
        if cfg.remove_root:
            keep_nodes.discard("root")
        if cfg.keep_sink:
            keep_nodes.add(cfg.sink_name)

        edges: List[Tuple[str, str]] = []
        for p, children in ptree_full.items():
            if p not in keep_nodes:
                continue
            for c in children:
                if c not in keep_nodes:
                    continue
                edges.append((p, c))
                edges.append((c, p))
        if cfg.keep_sink:
            for n in [n for n in keep_nodes if n != cfg.sink_name]:
                edges.append((cfg.sink_name, n))
                edges.append((n, cfg.sink_name))

        all_nodes = sorted(list(keep_nodes))
        idx = {n: i for i, n in enumerate(all_nodes)}
        edge_pairs = [[idx[u], idx[v]] for (u, v) in edges if u in idx and v in idx]
        real_nodes_distilled = sorted([n for n in all_nodes if n in physical_fields])
        node_roles, readout_indices = build_node_roles_and_readout(
            all_nodes,
            real_nodes_distilled,
            virtual_sink_name=cfg.sink_name,
            sink_in_readout=bool(cfg.sink_in_readout),
        )
        out_graphs[expert_name] = {
            "real_nodes_distilled": real_nodes_distilled,
            "all_nodes_distilled": all_nodes,
            "field_to_node_idx_distilled": idx,
            "edge_index_distilled": edge_pairs,
            "node_roles": node_roles,
            "readout_node_indices": readout_indices,
            "meta": {
                "topk_fields": topk_fields,
                "topk_requested": int(cfg.topk_per_expert),
                "available_real_fields": int(len(real_nodes_full)),
                "topk_selection_mode": selection_mode,
                "ptg_root_mode": str(cfg.ptg_root_mode),
                "sink_in_readout": bool(cfg.sink_in_readout),
            },
        }
        full_nodes = set(ptree_full.keys())
        for vv in ptree_full.values():
            full_nodes.update(vv)
        summary_rows.append(
            {
                "expert_name": expert_name,
                "topk": int(cfg.topk_per_expert),
                "topk_selected_real_fields": int(len(topk_fields)),
                "topk_selection_mode": selection_mode,
                "full_nodes": int(len(full_nodes)),
                "distilled_nodes": int(len(all_nodes)),
                "node_compression_ratio": float(len(all_nodes) / max(1, len(full_nodes))),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{cfg.dataset_name}_ptgd_topk{cfg.topk_per_expert}_plusk_noroot_sink.json"
    out_csv = out_dir / f"{cfg.dataset_name}_ptgd_topk{cfg.topk_per_expert}_plusk_noroot_sink_summary.csv"
    out_obj = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": cfg.dataset_name,
        "topk_per_expert": int(cfg.topk_per_expert),
        "keep_sink": bool(cfg.keep_sink),
        "sink_name": cfg.sink_name,
        "remove_root": bool(cfg.remove_root),
        "enabled_layers": list(cfg.enabled_layers),
        "drop_field_names": configured_drop_fields(cfg.drop_field_names),
        "schema_dropped_columns": dropped_columns,
        "expert_graphs": out_graphs,
    }
    out_json.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_json, out_csv


def build_label_mapping(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, int]:
    all_labels = set()
    for d in (train_df, val_df, test_df):
        if "label" in d.columns:
            all_labels.update(d["label"].astype(str).tolist())
    return {name: i for i, name in enumerate(sorted(all_labels))}


def ensure_label_columns(df: pd.DataFrame, label_to_id: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "label" not in out.columns:
        out["label"] = "ssl"
    out["label"] = out["label"].astype(str)
    out["label_id"] = out["label"].map(label_to_id).fillna(0).astype(int)
    return out


def build_distilled_dataloaders(
    cfg: E2EConfig,
    distilled_spec_path: Optional[str],
    *,
    eval_only: bool = False,
):
    return build_unified_dataloaders(cfg, distilled_spec_path, eval_only=eval_only)


def load_distilled_teacher_model(cfg: E2EConfig, train_ds: GNNTrafficDataset, num_classes: int, device: torch.device, ckpt_path: Path) -> HierarchicalMoE:
    vocab_path = str(resolve_effective_vocab_path(cfg))
    model = HierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=cfg.student_hidden_dim,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        numerical_mode=cfg.numerical_mode,
        ngi_salience_mode=cfg.ngi_salience_mode,
        ngi_temperature=cfg.ngi_temperature,
        flow_readout_mode=cfg.flow_readout_mode,
        max_packets_per_flow=cfg.flow_micro_packets_per_flow,
        prune_unused_field_embedders=cfg.prune_unused_field_embedders,
    ).to(device)
    obj = torch.load(str(ckpt_path), map_location=device)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    state = adapt_gat_state_keys(state, model.state_dict())
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def compute_mean_gate_weights(model: HierarchicalMoE, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    sum_w = None
    n = 0
    for batch in tqdm(loader, desc="[Path] collect gate weights", leave=True):
        batch = move_batch_to_device(batch, device)
        _ = model(batch)
        ew = getattr(model, "_latest_expert_weights", None)
        if ew is None:
            continue
        avg = ew.detach().mean(dim=0).cpu()
        if sum_w is None:
            sum_w = torch.zeros_like(avg)
        sum_w += avg
        n += 1
    if sum_w is None or n == 0:
        return {k: 0.0 for k in model.gnn_expert_names}
    mean_w = (sum_w / float(n)).tolist()
    return {name: float(w) for name, w in zip(model.gnn_expert_names, mean_w)}


def compute_ngi_coverage(ngi_csv_path: Path, train_ds: GNNTrafficDataset) -> Dict[str, float]:
    ngi = pd.read_csv(ngi_csv_path)
    ngimap = {(str(r["expert_name"]), str(r["feature_name"])): float(r["importance_score"]) for _, r in ngi.iterrows()}
    coverage: Dict[str, float] = {}
    for expert_name, expert_fields in train_ds.expert_definitions.items():
        fields = sorted([f for f in expert_fields if isinstance(f, str)])
        numer = sum(float(ngimap.get((expert_name, f), 0.0)) for f in fields)
        denom = float(ngi[ngi["expert_name"] == expert_name]["importance_score"].sum())
        coverage[expert_name] = float(numer / denom) if denom > 0 else 0.0
    return coverage


def compute_expert_flops(cfg: E2EConfig, train_ds: GNNTrafficDataset) -> Dict[str, float]:
    rep = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=cfg.student_hidden_dim,
        num_heads=cfg.num_heads,
        packets_per_batch=1,
        train_multiplier=3.0,
    )
    detail = rep.get("experts", {}) or {}
    return {k: float(v.get("forward_flops_per_packet", 0.0)) for k, v in detail.items()}


def compute_path_scores(gate_mean: Dict[str, float], ngi_cov: Dict[str, float], flops: Dict[str, float], cfg: E2EConfig) -> Dict[str, Dict[str, float]]:
    res: Dict[str, Dict[str, float]] = {}
    for k in sorted(list(set(gate_mean.keys()).intersection(set(ngi_cov.keys())))):
        g = max(0.0, float(gate_mean.get(k, 0.0)))
        n = max(0.0, float(ngi_cov.get(k, 0.0)))
        c = max(1.0, float(flops.get(k, 1.0)))
        if cfg.path_score_formula == "gate":
            s = g
        elif cfg.path_score_formula == "ngi":
            s = n
        elif cfg.path_score_formula == "gate_ngi":
            s = (g ** cfg.score_alpha) * (n ** cfg.score_beta)
        else:
            s = ((g ** cfg.score_alpha) * (n ** cfg.score_beta)) / (c ** cfg.score_gamma)
        res[k] = {"mean_gate": g, "ngi_coverage": n, "flops_cost": c, "score": float(s)}
    return res


def estimate_lite_head_flops_per_packet(
    hidden_dim: int,
    kept_count: int,
    aggregator_out_dim: int,
    gate_hidden_divisor: int = 4,
    agg_expand_ratio: float = 1.0,
) -> int:
    h = int(hidden_dim)
    n = int(max(1, kept_count))
    div = int(max(1, gate_hidden_divisor))
    mid = int(max(1, h // div))
    agg_mid = int(max(1, round(h * float(agg_expand_ratio))))
    # keep same rough counting style as pipeline flops estimator (mul-add dominant linear terms)
    gating_flops = (h * n * mid) + (mid * n)
    agg_flops = (h * agg_mid) + (agg_mid * aggregator_out_dim)
    # weighted fusion (stack * weights + sum)
    fusion_flops = n * h
    return int(gating_flops + agg_flops + fusion_flops)


def build_path_spec(cfg: E2EConfig, score_map: Dict[str, Dict[str, float]], top_m: int, base_spec_path: str, out_dir: Path) -> Dict[str, Any]:
    sorted_items = sorted(score_map.items(), key=lambda kv: kv[1]["score"], reverse=True)
    kept = [k for k, _ in sorted_items[:max(1, int(top_m))]]
    dropped = [k for k, _ in sorted_items[max(1, int(top_m)) :]]
    obj = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": cfg.dataset_name,
        "base_ptgd_spec": base_spec_path,
        "score_source": "distilled",
        "score_formula": cfg.path_score_formula,
        "score_alpha": cfg.score_alpha,
        "score_beta": cfg.score_beta,
        "score_gamma": cfg.score_gamma,
        "top_m": int(top_m),
        "kept_paths": kept,
        "dropped_paths": dropped,
        "path_scores": score_map,
    }
    out_path = out_dir / f"path_spec_top{int(top_m)}.json"
    out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    obj["path_spec_path"] = str(out_path)
    return obj


class LitePathHeadModel(nn.Module):
    def __init__(
        self,
        base: HierarchicalMoE,
        kept_names: List[str],
        gate_hidden_divisor: int = 4,
        agg_expand_ratio: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.kept_names = [n for n in kept_names if n in self.base.gnn_expert_names]
        if not self.kept_names:
            raise RuntimeError("kept_names is empty")
        h = int(self.base.hidden_dim)
        n = len(self.kept_names)
        div = int(max(1, gate_hidden_divisor))
        gate_mid = int(max(1, h // div))
        agg_mid = int(max(1, round(h * float(agg_expand_ratio))))
        self.gating_lite = nn.Sequential(nn.Linear(h * n, gate_mid), nn.ReLU(), nn.Linear(gate_mid, n))
        self.aggregator_lite = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, agg_mid),
            nn.LeakyReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(agg_mid, self.base.aggregator[-1].out_features),
        )

    def forward(self, batch_dict: Dict[str, Any]) -> torch.Tensor:
        embs = []
        for name in self.kept_names:
            if name not in batch_dict:
                continue
            emb, _ = self.base.experts[name](batch_dict[name])
            embs.append(emb)
        if not embs:
            raise RuntimeError("No embedding produced")
        z = torch.cat(embs, dim=1)
        w = torch.sigmoid(self.gating_lite(z)).unsqueeze(-1)
        stacked = torch.stack(embs, dim=1)
        fused = torch.sum(stacked * w, dim=1)
        return self.aggregator_lite(fused)


def kd_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    t = max(float(T), 1e-6)
    p_t = F.softmax(teacher_logits / t, dim=1)
    log_p_s = F.log_softmax(student_logits / t, dim=1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)


@torch.no_grad()
def evaluate_lite_flow(
    model: LitePathHeadModel,
    teacher: HierarchicalMoE,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    drop_fields: Optional[List[str]] = None,
) -> Dict[str, float]:
    model.eval()
    teacher.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_items = 0
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_fields)
        any_key = next(k for k, v in batch.items() if hasattr(v, "y"))
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids", None)
        logits_s = model(batch)
        flow_logits_s, flow_labels, _ = aggregate_logits_by_flow_tensor(logits_s, labels, flow_ids, num_classes, method="mean_logits")
        if flow_logits_s.size(0) == 0:
            continue
        loss = F.cross_entropy(flow_logits_s, flow_labels)
        total_loss += float(loss.item()) * int(flow_labels.size(0))
        total_items += int(flow_labels.size(0))
        pred = torch.argmax(flow_logits_s, dim=1).detach().cpu()
        gt = flow_labels.detach().cpu()
        for t, p in zip(gt.view(-1), pred.view(-1)):
            if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
                cm[int(t), int(p)] += 1
    metrics = calculate_metrics(cm)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics


def train_lite_path_one(
    cfg: E2EConfig,
    kept_paths: List[str],
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: DataLoader,
    teacher: HierarchicalMoE,
    device: torch.device,
    num_classes: int,
    expert_forward_flops_per_packet: Optional[Dict[str, float]] = None,
    ckpt_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    student_backbone = copy.deepcopy(teacher).to(device)
    for p in student_backbone.parameters():
        p.requires_grad = False
    lite = LitePathHeadModel(
        base=student_backbone,
        kept_names=kept_paths,
        gate_hidden_divisor=cfg.lite_gate_hidden_divisor,
        agg_expand_ratio=cfg.lite_agg_expand_ratio,
    ).to(device)
    for p in lite.base.parameters():
        p.requires_grad = False
    optimizer = optim.AdamW([p for p in lite.parameters() if p.requires_grad], lr=cfg.lite_lr, weight_decay=cfg.lite_weight_decay)
    best_val = -1.0
    best_state = None
    for _ in tqdm(range(int(cfg.lite_epochs)), desc="[Lite] epochs", leave=True):
        lite.train()
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=list(cfg.drop_field_names))
            any_key = next(k for k, v in batch.items() if hasattr(v, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            logits_s = lite(batch)
            with torch.no_grad():
                logits_t, _ = teacher(batch)
            flow_logits_s, flow_labels, _ = aggregate_logits_by_flow_tensor(logits_s, labels, flow_ids, num_classes, method="mean_logits")
            flow_logits_t, _, _ = aggregate_logits_by_flow_tensor(logits_t, labels, flow_ids, num_classes, method="mean_logits")
            if flow_logits_s.size(0) == 0:
                continue
            ce = F.cross_entropy(flow_logits_s, flow_labels)
            kd = kd_kl(flow_logits_s, flow_logits_t.detach(), T=cfg.kd_temperature)
            loss = (1.0 - float(cfg.kd_alpha)) * ce + float(cfg.kd_alpha) * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lite.parameters(), max_norm=1.0)
            optimizer.step()
        if val_loader is not None:
            vm = evaluate_lite_flow(lite, teacher, val_loader, device, num_classes, list(cfg.drop_field_names))
            if float(vm.get("f1_macro", 0.0)) > best_val:
                best_val = float(vm["f1_macro"])
                best_state = {k: v.detach().cpu().clone() for k, v in lite.state_dict().items()}
    if best_state is not None:
        lite.load_state_dict(best_state, strict=True)
    if ckpt_out_path is not None:
        payload = {
            "lite_state_dict": lite.state_dict(),
            "kept_paths": kept_paths,
            "hidden_dim": int(cfg.student_hidden_dim),
            "num_classes": int(num_classes),
        }
        torch.save(payload, str(ckpt_out_path))
    tm = evaluate_lite_flow(lite, teacher, test_loader, device, num_classes, list(cfg.drop_field_names))
    lite_params_total = int(sum(p.numel() for p in lite.parameters()))
    lite_head_params_total = int(sum(p.numel() for p in lite.gating_lite.parameters()) + sum(p.numel() for p in lite.aggregator_lite.parameters()))
    packets_per_batch = int(cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch) if cfg.enable_flow_centric_batching else int(cfg.batch_size)
    kept_expert_flops_pkt = 0.0
    if expert_forward_flops_per_packet:
        for name in kept_paths:
            kept_expert_flops_pkt += float(expert_forward_flops_per_packet.get(name, 0.0))
    head_flops_pkt = estimate_lite_head_flops_per_packet(
        hidden_dim=cfg.student_hidden_dim,
        kept_count=len(kept_paths),
        aggregator_out_dim=int(lite.base.aggregator[-1].out_features),
        gate_hidden_divisor=cfg.lite_gate_hidden_divisor,
        agg_expand_ratio=cfg.lite_agg_expand_ratio,
    )
    lite_forward_flops_per_batch = float((kept_expert_flops_pkt + float(head_flops_pkt)) * packets_per_batch)
    lite_train_flops_per_batch = float(lite_forward_flops_per_batch * 3.0)
    out = {
        "kept_paths": kept_paths,
        "best_val_f1_macro": best_val if best_val >= 0 else None,
        "test_metrics": tm,
        "lite_params_total": lite_params_total,
        "lite_head_params_total": lite_head_params_total,
        "lite_forward_flops_per_batch": lite_forward_flops_per_batch,
        "lite_train_flops_per_batch": lite_train_flops_per_batch,
        "lite_ckpt_path": str(ckpt_out_path) if ckpt_out_path is not None else None,
    }
    del lite
    del student_backbone
    release_memory("after_one_topm_trial")
    return out


class LiteJointProjector(nn.Module):
    """Training-only per-expert projectors; excluded from deploy checkpoints."""

    def __init__(self, expert_names: List[str], student_dim: int, teacher_dim: int):
        super().__init__()
        self.projectors = nn.ModuleDict({
            name: nn.Linear(int(student_dim), int(teacher_dim))
            for name in expert_names
        })


def _topk_indices(scores: torch.Tensor, keep: int) -> torch.Tensor:
    keep = min(int(keep), int(scores.numel()))
    if keep <= 0:
        raise ValueError("Projection must keep at least one channel.")
    return torch.topk(scores.detach().float().cpu(), k=keep, largest=True).indices.sort().values


def _expanded_head_indices(indices: torch.Tensor, teacher_dim: int, num_heads: int) -> torch.Tensor:
    return torch.cat([indices + head * int(teacher_dim) for head in range(int(num_heads))])


_GAT_LINEAR_ATTRS: Tuple[str, ...] = ("lin", "lin_src", "lin_dst", "lin_l", "lin_r")
_GAT_SRC_ATT_ATTRS: Tuple[str, ...] = ("att_src", "att_l")
_GAT_DST_ATT_ATTRS: Tuple[str, ...] = ("att_dst", "att_r")


def _iter_unique_gat_linears(conv: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return GATConv linear modules across PyG versions.

    PyG has used different internal names for GATConv projections:
    `lin`, `lin_src`/`lin_dst`, and older `lin_l`/`lin_r`.  The Lite
    channel-projection initializer should not depend on one specific version.
    """
    out: List[Tuple[str, nn.Module]] = []
    seen: Set[int] = set()
    for attr in _GAT_LINEAR_ATTRS:
        module = getattr(conv, attr, None)
        if module is None or not hasattr(module, "weight"):
            continue
        ident = id(module)
        if ident in seen:
            continue
        seen.add(ident)
        out.append((attr, module))
    return out


def _get_compatible_gat_linear(src_conv: nn.Module, dst_attr: str) -> nn.Module:
    src_linears = dict(_iter_unique_gat_linears(src_conv))
    preferred: Dict[str, Tuple[str, ...]] = {
        "lin": ("lin", "lin_src", "lin_l", "lin_dst", "lin_r"),
        "lin_src": ("lin_src", "lin", "lin_l", "lin_dst", "lin_r"),
        "lin_dst": ("lin_dst", "lin", "lin_r", "lin_src", "lin_l"),
        "lin_l": ("lin_l", "lin", "lin_src", "lin_r", "lin_dst"),
        "lin_r": ("lin_r", "lin", "lin_dst", "lin_l", "lin_src"),
    }
    for attr in preferred.get(dst_attr, (dst_attr, "lin", "lin_src", "lin_l", "lin_dst", "lin_r")):
        module = src_linears.get(attr)
        if module is not None:
            return module
    available = ", ".join(src_linears.keys()) or "<none>"
    raise AttributeError(f"Could not find a compatible GATConv linear for '{dst_attr}'. Available source linears: {available}")


def _iter_gat_attention_tensors(conv: nn.Module, kind: str) -> List[Tuple[str, torch.Tensor]]:
    attrs = _GAT_SRC_ATT_ATTRS if kind == "src" else _GAT_DST_ATT_ATTRS
    out: List[Tuple[str, torch.Tensor]] = []
    seen: Set[int] = set()
    for attr in attrs:
        tensor = getattr(conv, attr, None)
        if tensor is None:
            continue
        ident = id(tensor)
        if ident in seen:
            continue
        seen.add(ident)
        out.append((attr, tensor))
    return out


def _get_compatible_gat_attention(src_conv: nn.Module, dst_attr: str, kind: str) -> torch.Tensor:
    src_tensors = dict(_iter_gat_attention_tensors(src_conv, kind))
    preferred = (dst_attr,) + ((_GAT_SRC_ATT_ATTRS if kind == "src" else _GAT_DST_ATT_ATTRS))
    for attr in preferred:
        tensor = src_tensors.get(attr)
        if tensor is not None:
            return tensor
    available = ", ".join(src_tensors.keys()) or "<none>"
    raise AttributeError(f"Could not find a compatible GATConv {kind} attention tensor for '{dst_attr}'. Available: {available}")


def _copy_projected_gat_attention(lite_conv: nn.Module, teacher_conv: nn.Module, hidden_idx: torch.Tensor, kind: str) -> None:
    for attr, lite_tensor in _iter_gat_attention_tensors(lite_conv, kind):
        teacher_tensor = _get_compatible_gat_attention(teacher_conv, attr, kind)
        lite_tensor.copy_(teacher_tensor[:, :, hidden_idx])


def _copy_projected_gat_linears(
    lite_conv: nn.Module,
    teacher_conv: nn.Module,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
) -> None:
    lite_linears = _iter_unique_gat_linears(lite_conv)
    if not lite_linears:
        available = ", ".join(k for k, _ in teacher_conv.named_modules())
        raise AttributeError(f"Lite GATConv has no recognized linear module. Teacher modules: {available}")
    for attr, lite_linear in lite_linears:
        teacher_linear = _get_compatible_gat_linear(teacher_conv, attr)
        lite_linear.weight.copy_(teacher_linear.weight[row_idx][:, col_idx])


def compute_hidden_channel_scores(teacher: HierarchicalMoE) -> torch.Tensor:
    d_teacher = int(teacher.hidden_dim)
    scores = torch.zeros(d_teacher, dtype=torch.float64)
    for expert in teacher.experts.values():
        scores += expert.abstract_node_embeddings.weight.detach().float().cpu().pow(2).sum(dim=0).double()
        scores += expert.align_norm.weight.detach().float().cpu().pow(2).double()
        for aligner in expert.aligners.values():
            scores += aligner.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        conv1 = expert.conv1
        heads = int(conv1.heads)
        conv1_linears = _iter_unique_gat_linears(conv1)
        if not conv1_linears:
            raise AttributeError("Teacher conv1 GATConv has no recognized linear module; expected one of lin/lin_src/lin_dst/lin_l/lin_r.")
        for _, linear in conv1_linears:
            w = linear.weight.detach().float().cpu()
            scores += w.pow(2).sum(dim=0).double()
            scores += w.view(heads, d_teacher, d_teacher).pow(2).sum(dim=(0, 2)).double()
        for _, att in _iter_gat_attention_tensors(conv1, "src") + _iter_gat_attention_tensors(conv1, "dst"):
            scores += att.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
        conv2 = expert.conv2
        conv2_linears = _iter_unique_gat_linears(conv2)
        if not conv2_linears:
            raise AttributeError("Teacher conv2 GATConv has no recognized linear module; expected one of lin/lin_src/lin_dst/lin_l/lin_r.")
        for _, linear in conv2_linears:
            w = linear.weight.detach().float().cpu()
            scores += w.pow(2).sum(dim=1).double()
            scores += w.view(d_teacher, heads, d_teacher).pow(2).sum(dim=(0, 1)).double()
        for _, att in _iter_gat_attention_tensors(conv2, "src") + _iter_gat_attention_tensors(conv2, "dst"):
            scores += att.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
    if getattr(teacher, "flow_readout_head", None) is not None:
        scores += score_flow_readout_hidden_channels(teacher.flow_readout_head)
    elif getattr(teacher, "aggregator", None) is not None:
        scores += teacher.aggregator[0].weight.detach().float().cpu().pow(2).double()
        scores += teacher.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=0).double()
    return scores


def _copy_exact_shape_parameters(student: nn.Module, teacher: nn.Module) -> None:
    student_state = student.state_dict()
    teacher_state = teacher.state_dict()
    for name, student_value in student_state.items():
        teacher_value = teacher_state.get(name)
        if teacher_value is not None and tuple(teacher_value.shape) == tuple(student_value.shape):
            student_value.copy_(teacher_value.detach().to(device=student_value.device, dtype=student_value.dtype))
    student.load_state_dict(student_state, strict=True)


def initialize_joint_projectors_from_channel_map(projector: LiteJointProjector, hidden_channels: torch.Tensor) -> None:
    with torch.no_grad():
        for linear in projector.projectors.values():
            linear.weight.zero_()
            linear.bias.zero_()
            for lite_idx, teacher_idx in enumerate(hidden_channels.tolist()):
                linear.weight[int(teacher_idx), int(lite_idx)] = 1.0


def initialize_lite_from_distilled(
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    projector: LiteJointProjector,
) -> Dict[str, Any]:
    d_teacher = int(teacher.hidden_dim)
    d_lite = int(student.hidden_dim)
    if d_lite > d_teacher:
        raise ValueError(f"Lite hidden dim {d_lite} cannot exceed teacher hidden dim {d_teacher}.")
    if list(student.gnn_expert_names) != list(teacher.gnn_expert_names):
        raise ValueError("Student and teacher expert paths differ; projection requires matching paths.")

    hidden_scores = compute_hidden_channel_scores(teacher)
    hidden_idx = _topk_indices(hidden_scores, d_lite)
    teacher_heads = int(next(iter(teacher.experts.values())).conv1.heads)
    lite_heads = int(next(iter(student.experts.values())).conv1.heads)
    if teacher_heads != lite_heads:
        raise ValueError("Student and teacher must use the same GAT head count.")
    teacher_head_idx = _expanded_head_indices(hidden_idx, d_teacher, teacher_heads)
    parameter_device = next(teacher.parameters()).device
    hidden_idx_device = hidden_idx.to(parameter_device)
    teacher_head_idx_device = teacher_head_idx.to(parameter_device)

    with torch.no_grad():
        _copy_exact_shape_parameters(student, teacher)
        for name in student.gnn_expert_names:
            lite_expert = student.experts[name]
            teacher_expert = teacher.experts[name]
            lite_expert.abstract_node_embeddings.weight.copy_(teacher_expert.abstract_node_embeddings.weight[:, hidden_idx_device])
            lite_expert.align_norm.weight.copy_(teacher_expert.align_norm.weight[hidden_idx_device])
            lite_expert.align_norm.bias.copy_(teacher_expert.align_norm.bias[hidden_idx_device])
            for aligner_name, lite_aligner in lite_expert.aligners.items():
                teacher_aligner = teacher_expert.aligners[aligner_name]
                lite_aligner.weight.copy_(teacher_aligner.weight[hidden_idx_device, :])
                lite_aligner.bias.copy_(teacher_aligner.bias[hidden_idx_device])

            _copy_projected_gat_attention(lite_expert.conv1, teacher_expert.conv1, hidden_idx_device, "src")
            _copy_projected_gat_attention(lite_expert.conv1, teacher_expert.conv1, hidden_idx_device, "dst")
            lite_expert.conv1.bias.copy_(teacher_expert.conv1.bias[teacher_head_idx_device])
            _copy_projected_gat_linears(
                lite_expert.conv1,
                teacher_expert.conv1,
                row_idx=teacher_head_idx_device,
                col_idx=hidden_idx_device,
            )

            _copy_projected_gat_attention(lite_expert.conv2, teacher_expert.conv2, hidden_idx_device, "src")
            _copy_projected_gat_attention(lite_expert.conv2, teacher_expert.conv2, hidden_idx_device, "dst")
            lite_expert.conv2.bias.copy_(teacher_expert.conv2.bias[hidden_idx_device])
            _copy_projected_gat_linears(
                lite_expert.conv2,
                teacher_expert.conv2,
                row_idx=hidden_idx_device,
                col_idx=teacher_head_idx_device,
            )

        num_experts = int(student.num_total_experts)
        gate_hidden_idx = _topk_indices(
            teacher.gating_network[0].weight.detach().float().cpu().pow(2).sum(dim=1)
            + teacher.gating_network[2].weight.detach().float().cpu().pow(2).sum(dim=0),
            int(student.gating_network[0].out_features),
        )
        gate_input_idx = torch.cat([hidden_idx + path_idx * d_teacher for path_idx in range(num_experts)])
        gate_hidden_idx_device = gate_hidden_idx.to(parameter_device)
        gate_input_idx_device = gate_input_idx.to(parameter_device)
        student.gating_network[0].weight.copy_(teacher.gating_network[0].weight[gate_hidden_idx_device][:, gate_input_idx_device])
        student.gating_network[0].bias.copy_(teacher.gating_network[0].bias[gate_hidden_idx_device])
        student.gating_network[2].weight.copy_(teacher.gating_network[2].weight[:, gate_hidden_idx_device])
        student.gating_network[2].bias.copy_(teacher.gating_network[2].bias)

        selected_flow_pool: List[int] = []
        selected_agg_hidden: List[int] = []
        if getattr(student, "flow_readout_head", None) is not None and getattr(teacher, "flow_readout_head", None) is not None:
            selected_flow_pool = project_flow_readout_head(
                student.flow_readout_head,
                teacher.flow_readout_head,
                hidden_idx,
            )
        elif getattr(student, "aggregator", None) is not None and getattr(teacher, "aggregator", None) is not None:
            agg_hidden_idx = _topk_indices(
                teacher.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=1)
                + teacher.aggregator[4].weight.detach().float().cpu().pow(2).sum(dim=0),
                int(student.aggregator[1].out_features),
            )
            agg_hidden_idx_device = agg_hidden_idx.to(parameter_device)
            student.aggregator[0].weight.copy_(teacher.aggregator[0].weight[hidden_idx_device])
            student.aggregator[0].bias.copy_(teacher.aggregator[0].bias[hidden_idx_device])
            student.aggregator[1].weight.copy_(teacher.aggregator[1].weight[agg_hidden_idx_device][:, hidden_idx_device])
            student.aggregator[1].bias.copy_(teacher.aggregator[1].bias[agg_hidden_idx_device])
            student.aggregator[4].weight.copy_(teacher.aggregator[4].weight[:, agg_hidden_idx_device])
            student.aggregator[4].bias.copy_(teacher.aggregator[4].bias)
            selected_agg_hidden = [int(x) for x in agg_hidden_idx.tolist()]
        initialize_joint_projectors_from_channel_map(projector, hidden_idx)

    return {
        "method": "distilled_channel_projection",
        "teacher_hidden_dim": d_teacher,
        "student_hidden_dim": d_lite,
        "selected_hidden_channels": [int(x) for x in hidden_idx.tolist()],
        "hidden_channel_scores": [float(x) for x in hidden_scores.tolist()],
        "selected_gate_hidden_channels": [int(x) for x in gate_hidden_idx.tolist()],
        "selected_aggregator_hidden_channels": selected_agg_hidden,
        "selected_flow_pool_channels": selected_flow_pool,
    }


def build_lite_joint_student(
    cfg: E2EConfig,
    train_ds: GNNTrafficDataset,
    num_classes: int,
    d_lite: int,
    device: torch.device,
) -> HierarchicalMoE:
    vocab_path = str(resolve_effective_vocab_path(cfg))
    return HierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=int(d_lite),
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        numerical_mode=cfg.numerical_mode,
        ngi_salience_mode=cfg.ngi_salience_mode,
        ngi_temperature=cfg.ngi_temperature,
        flow_readout_mode=cfg.flow_readout_mode,
        max_packets_per_flow=cfg.flow_micro_packets_per_flow,
        prune_unused_field_embedders=cfg.prune_unused_field_embedders,
    ).to(device)


def unpack_logits_and_experts(model: HierarchicalMoE, batch: Dict[str, Any]):
    logits, _, experts = model(batch, return_expert_embeddings=True)
    return logits, experts


def embedding_kd_loss(
    student_embeddings: Dict[str, torch.Tensor],
    teacher_embeddings: Dict[str, torch.Tensor],
    projector: LiteJointProjector,
    normalize: bool,
) -> torch.Tensor:
    common = sorted(set(student_embeddings).intersection(teacher_embeddings).intersection(projector.projectors))
    if not common:
        sample = next(iter(student_embeddings.values()))
        return torch.zeros((), device=sample.device, dtype=sample.dtype)
    losses = []
    for name in common:
        student_z = projector.projectors[name](student_embeddings[name])
        teacher_z = teacher_embeddings[name].detach()
        if normalize:
            student_z = F.normalize(student_z, p=2, dim=1)
            teacher_z = F.normalize(teacher_z, p=2, dim=1)
        losses.append(F.mse_loss(student_z, teacher_z))
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate_lite_joint(
    model: HierarchicalMoE,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    drop_fields: List[str],
) -> Dict[str, float]:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_items = 0
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_fields)
        any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids", None)
        logits, _ = model(batch)
        flow_logits, flow_labels, _ = aggregate_logits_by_flow_tensor(
            packet_logits=logits,
            packet_labels=labels,
            flow_ids=flow_ids,
            num_classes=num_classes,
            method="mean_logits",
        )
        if flow_logits.size(0) == 0:
            continue
        loss = F.cross_entropy(flow_logits, flow_labels)
        total_loss += float(loss.item()) * int(flow_labels.size(0))
        total_items += int(flow_labels.size(0))
        pred = torch.argmax(flow_logits, dim=1).detach().cpu()
        truth = flow_labels.detach().cpu()
        for target, output in zip(truth.view(-1), pred.view(-1)):
            if 0 <= int(target) < num_classes and 0 <= int(output) < num_classes:
                cm[int(target), int(output)] += 1
    metrics = calculate_metrics(cm)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics


def train_lite_joint_l1(
    cfg: E2EConfig,
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    num_classes: int,
    device: torch.device,
) -> Dict[str, Any]:
    mode = str(cfg.lite_joint_l1_mode)
    if mode == "none" or int(cfg.lite_joint_l1_epochs) <= 0:
        return {"mode": "none", "history": [], "best_epoch": None, "best_val_f1_macro": None}
    for parameter in student.parameters():
        parameter.requires_grad = True
    if mode == "head_only":
        for parameter in student.experts.parameters():
            parameter.requires_grad = False
        for parameter in student.shared_field_embedder.parameters():
            parameter.requires_grad = False
    if cfg.optimizer_no_decay_gates:
        trainable_named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
        l1_groups = build_stabilized_adamw_groups(
            trainable_named,
            base_lr=cfg.lite_joint_l1_lr,
            weight_decay=cfg.lite_joint_weight_decay,
            no_decay_gates=True,
            router_lr_multiplier=cfg.stage_b_gate_lr_multiplier,
        )
        optimizer = optim.AdamW(l1_groups)
    else:
        trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
        optimizer = optim.AdamW(trainable, lr=cfg.lite_joint_l1_lr, weight_decay=cfg.lite_joint_weight_decay)
    best_val = -1.0
    best_epoch = None
    best_state = None
    history = []
    for epoch in range(int(cfg.lite_joint_l1_epochs)):
        set_seed(cfg.seed + epoch, deterministic=True)
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        student.train()
        total_loss = 0.0
        total_items = 0
        for batch in tqdm(train_loader, desc=f"[LiteJoint-L1] {epoch + 1}/{cfg.lite_joint_l1_epochs}", leave=False):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=list(cfg.drop_field_names))
            any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            logits_s, _ = student(batch)
            flow_s, flow_labels, _ = aggregate_logits_by_flow_tensor(logits_s, labels, flow_ids, num_classes, method="mean_logits")
            if flow_s.size(0) == 0:
                continue
            ce = F.cross_entropy(flow_s, flow_labels)
            loss = ce
            if cfg.lite_joint_l1_use_logits_kd:
                with torch.no_grad():
                    logits_t, _ = teacher(batch)
                flow_t, _, _ = aggregate_logits_by_flow_tensor(logits_t, labels, flow_ids, num_classes, method="mean_logits")
                kd = kd_kl(flow_s, flow_t.detach(), cfg.lite_joint_kd_temperature)
                loss = (1.0 - float(cfg.lite_joint_l1_kd_alpha)) * ce + float(cfg.lite_joint_l1_kd_alpha) * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * int(flow_labels.size(0))
            total_items += int(flow_labels.size(0))
        record = {"epoch": int(epoch + 1), "train_loss": total_loss / max(1, total_items)}
        if val_loader is not None:
            val_metrics = evaluate_lite_joint(student, val_loader, device, num_classes, list(cfg.drop_field_names))
            record["val_f1_macro"] = maybe_float(val_metrics.get("f1_macro"))
            if float(val_metrics.get("f1_macro", 0.0)) > best_val:
                best_val = float(val_metrics["f1_macro"])
                best_epoch = int(epoch + 1)
                best_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
        history.append(record)
    if best_state is not None:
        student.load_state_dict(best_state, strict=True)
    return {"mode": mode, "history": history, "best_epoch": best_epoch, "best_val_f1_macro": best_val if best_val >= 0 else None}


def train_lite_joint_l2(
    cfg: E2EConfig,
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    projector: LiteJointProjector,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    num_classes: int,
    device: torch.device,
    lambda_emb: float,
) -> Dict[str, Any]:
    for parameter in student.parameters():
        parameter.requires_grad = True
    if cfg.optimizer_no_decay_gates:
        named_l2 = list(student.named_parameters()) + [
            (f"projector.{n}", p) for n, p in projector.named_parameters()
        ]
        l2_groups = build_stabilized_adamw_groups(
            named_l2,
            base_lr=cfg.lite_joint_l2_lr,
            weight_decay=cfg.lite_joint_weight_decay,
            no_decay_gates=True,
            router_lr_multiplier=cfg.stage_b_gate_lr_multiplier,
        )
        optimizer = optim.AdamW(l2_groups)
    else:
        optimizer = optim.AdamW(
            list(student.parameters()) + list(projector.parameters()),
            lr=cfg.lite_joint_l2_lr,
            weight_decay=cfg.lite_joint_weight_decay,
        )
    lite_criterion: Optional[nn.Module] = None
    if str(cfg.flow_loss_mode).strip().lower() == "class_balanced_focal":
        ds_obj = getattr(train_loader, "dataset", None)
        alpha_l2 = (
            ClassBalancedFocalLoss.compute_alpha_from_flow_labels(ds_obj.flow_ids, ds_obj.labels, num_classes)
            if ds_obj is not None and hasattr(ds_obj, "flow_ids") and hasattr(ds_obj, "labels")
            else None
        )
        lite_criterion = ClassBalancedFocalLoss(alpha=alpha_l2, gamma=float(cfg.focal_gamma)).to(device)
    best_val = -1.0
    best_epoch = None
    best_student_state = None
    best_projector_state = None
    history = []
    offset = 0 if cfg.lite_joint_l1_mode == "none" else int(cfg.lite_joint_l1_epochs)
    for epoch in range(int(cfg.lite_joint_l2_epochs)):
        set_seed(cfg.seed + offset + epoch, deterministic=True)
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(offset + epoch)
        student.train()
        projector.train()
        total_loss = total_ce = total_kd = total_emb = 0.0
        total_items = 0
        for batch in tqdm(train_loader, desc=f"[LiteJoint-L2 d={student.hidden_dim} emb={lambda_emb:g}] {epoch + 1}/{cfg.lite_joint_l2_epochs}", leave=False):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=list(cfg.drop_field_names))
            any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            if float(lambda_emb) > 0.0:
                logits_s, expert_s = unpack_logits_and_experts(student, batch)
                with torch.no_grad():
                    logits_t, expert_t = unpack_logits_and_experts(teacher, batch)
            else:
                logits_s, step_gates = student(batch)
                with torch.no_grad():
                    logits_t, _ = teacher(batch)
            flow_s, flow_labels, _ = aggregate_logits_by_flow_tensor(logits_s, labels, flow_ids, num_classes, method="mean_logits")
            flow_t, _, _ = aggregate_logits_by_flow_tensor(logits_t, labels, flow_ids, num_classes, method="mean_logits")
            if flow_s.size(0) == 0:
                continue
            ce = lite_criterion(flow_s, flow_labels) if lite_criterion is not None else F.cross_entropy(flow_s, flow_labels)
            kd = kd_kl(flow_s, flow_t.detach(), cfg.lite_joint_kd_temperature)
            emb = (
                embedding_kd_loss(expert_s, expert_t, projector, normalize=cfg.lite_joint_normalize_embeddings)
                if float(lambda_emb) > 0.0
                else torch.zeros((), device=ce.device, dtype=ce.dtype)
            )
            loss = (1.0 - float(cfg.lite_joint_kd_alpha)) * ce + float(cfg.lite_joint_kd_alpha) * kd + float(lambda_emb) * emb
            if float(cfg.informative_packet_aux_weight) > 0.0 and hasattr(student, "compute_informative_packet_aux_loss"):
                loss = loss + float(cfg.informative_packet_aux_weight) * student.compute_informative_packet_aux_loss(
                    labels,
                    batch.get("informative_mask"),
                    loss_fn=lite_criterion,
                )
            if (float(cfg.router_z_weight) > 0.0 or float(cfg.router_floor_weight) > 0.0) and hasattr(
                student, "compute_router_anticollapse_loss"
            ):
                loss = loss + student.compute_router_anticollapse_loss(
                    z_weight=float(cfg.router_z_weight),
                    floor_weight=float(cfg.router_floor_weight),
                    floor_tau=float(cfg.router_floor_tau),
                )
            if float(cfg.field_gate_entropy_weight) > 0.0 and float(lambda_emb) <= 0.0 and hasattr(
                student, "compute_field_gate_entropy"
            ):
                loss = loss + float(cfg.field_gate_entropy_weight) * student.compute_field_gate_entropy(step_gates)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(projector.parameters()), max_norm=1.0)
            optimizer.step()
            items = int(flow_labels.size(0))
            total_loss += float(loss.item()) * items
            total_ce += float(ce.item()) * items
            total_kd += float(kd.item()) * items
            total_emb += float(emb.item()) * items
            total_items += items
        record = {
            "epoch": int(epoch + 1),
            "train_loss": total_loss / max(1, total_items),
            "ce_loss": total_ce / max(1, total_items),
            "logits_kd_loss": total_kd / max(1, total_items),
            "embedding_kd_loss": total_emb / max(1, total_items),
        }
        if val_loader is not None:
            val_metrics = evaluate_lite_joint(student, val_loader, device, num_classes, list(cfg.drop_field_names))
            record["val_f1_macro"] = maybe_float(val_metrics.get("f1_macro"))
            if float(val_metrics.get("f1_macro", 0.0)) > best_val:
                best_val = float(val_metrics["f1_macro"])
                best_epoch = int(epoch + 1)
                best_student_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
                best_projector_state = {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()}
        history.append(record)
    if best_student_state is not None:
        student.load_state_dict(best_student_state, strict=True)
    if best_projector_state is not None:
        projector.load_state_dict(best_projector_state, strict=True)
    return {"history": history, "best_epoch": best_epoch, "best_val_f1_macro": best_val if best_val >= 0 else None}


def train_lite_joint_one(
    cfg: E2EConfig,
    d_lite: int,
    lambda_emb: float,
    train_ds: GNNTrafficDataset,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: DataLoader,
    teacher: HierarchicalMoE,
    device: torch.device,
    num_classes: int,
    out_dir: Path,
) -> Dict[str, Any]:
    set_seed(cfg.seed, deterministic=True)
    student = build_lite_joint_student(cfg, train_ds, num_classes, int(d_lite), device)
    projector = LiteJointProjector(list(student.gnn_expert_names), int(d_lite), int(cfg.student_hidden_dim)).to(device)
    projection_metadata: Dict[str, Any] = {"method": "random"}
    if cfg.lite_joint_student_init_mode == "distilled_channel_projection":
        projection_metadata = initialize_lite_from_distilled(student, teacher, projector)

    tag = f"d{int(d_lite)}_emb{str(float(lambda_emb)).replace('.', 'p')}"
    projection_path = out_dir / f"lite_joint_kd_{tag}_projection_metadata.json"
    projection_path.write_text(json.dumps(to_jsonable(projection_metadata), indent=2, ensure_ascii=False), encoding="utf-8")
    l1 = train_lite_joint_l1(cfg, student, teacher, train_loader, val_loader, num_classes, device)
    l2 = train_lite_joint_l2(cfg, student, teacher, projector, train_loader, val_loader, num_classes, device, lambda_emb)
    test_metrics = evaluate_lite_joint(student, test_loader, device, num_classes, list(cfg.drop_field_names))
    deploy_params = int(sum(parameter.numel() for parameter in student.parameters()))
    projector_params = int(sum(parameter.numel() for parameter in projector.parameters()))
    packets_per_batch = int(cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch) if cfg.enable_flow_centric_batching else int(cfg.batch_size)
    flops = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=int(d_lite),
        num_heads=cfg.num_heads,
        packets_per_batch=packets_per_batch,
        train_multiplier=3.0,
    )
    forward_flops = maybe_float(flops.get("forward_flops_per_batch"))
    f1_macro = maybe_float(test_metrics.get("f1_macro"))
    lite_variant_name = get_lite_variant_name(cfg, int(d_lite))
    train_path = out_dir / f"lite_joint_kd_{tag}_train.pth"
    deploy_path = out_dir / f"lite_joint_kd_{tag}_deploy.pth"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "projector_state_dict": projector.state_dict(),
            "stage": "l2",
            "lite_variant_name": lite_variant_name,
            "d_lite": int(d_lite),
            "lambda_emb": float(lambda_emb),
            "projection_metadata": projection_metadata,
            "l1": l1,
            "l2": l2,
            "test_metrics": test_metrics,
            "config": asdict(cfg),
        },
        str(train_path),
    )
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "stage": "deploy",
            "lite_variant_name": lite_variant_name,
            "d_lite": int(d_lite),
            "lambda_emb": float(lambda_emb),
            "num_classes": int(num_classes),
            "test_metrics": test_metrics,
        },
        str(deploy_path),
    )
    result = {
        "model_variant": "lite_joint_kd",
        "lite_variant_name": lite_variant_name,
        "d_lite": int(d_lite),
        "lambda_emb": float(lambda_emb),
        "student_init_mode": cfg.lite_joint_student_init_mode,
        "normalize_embeddings": bool(cfg.lite_joint_normalize_embeddings),
        "l1_mode": cfg.lite_joint_l1_mode,
        "l1_best_epoch": l1.get("best_epoch"),
        "l1_best_val_f1_macro": l1.get("best_val_f1_macro"),
        "l2_best_epoch": l2.get("best_epoch"),
        "best_val_f1_macro": l2.get("best_val_f1_macro"),
        "test_accuracy": maybe_float(test_metrics.get("accuracy")),
        "test_f1_macro": f1_macro,
        "test_loss": maybe_float(test_metrics.get("loss")),
        "deploy_params_total": deploy_params,
        "projector_params_train_only": projector_params if float(lambda_emb) > 0.0 else 0,
        "projector_params_allocated": projector_params,
        "train_params_total": int(deploy_params + (projector_params if float(lambda_emb) > 0.0 else 0)),
        "deploy_forward_flops_per_batch": forward_flops,
        "f1_per_million_params": safe_div(f1_macro, safe_div(float(deploy_params), 1e6)),
        "f1_per_gflop": safe_div(f1_macro, safe_div(forward_flops, 1e9) if forward_flops else None),
        # aliases consumed by the existing comparison summary helper
        "lite_params_total": deploy_params,
        "lite_forward_flops_per_batch": forward_flops,
        "lite_ckpt_path": str(deploy_path),
        "train_ckpt_path": str(train_path),
        "projection_metadata_path": str(projection_path),
    }
    report_path = out_dir / f"lite_joint_kd_{tag}_report.json"
    report_path.write_text(json.dumps(to_jsonable({"result": result, "l1": l1, "l2": l2}), indent=2, ensure_ascii=False), encoding="utf-8")
    result["report_path"] = str(report_path)
    del student
    del projector
    release_memory(f"after_lite_joint_d{int(d_lite)}_emb{lambda_emb:g}")
    return result


def run_lite_joint_phase(
    cfg: E2EConfig,
    train_ds: GNNTrafficDataset,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: DataLoader,
    distilled_teacher: HierarchicalMoE,
    device: torch.device,
    num_classes: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for d_lite in cfg.lite_joint_d_lite_values:
        for lambda_emb in cfg.lite_joint_lambda_emb_values:
            rows.append(
                train_lite_joint_one(
                    cfg,
                    int(d_lite),
                    float(lambda_emb),
                    train_ds,
                    train_loader,
                    val_loader,
                    test_loader,
                    distilled_teacher,
                    device,
                    num_classes,
                    out_dir,
                )
            )
    pd.DataFrame(rows).sort_values("test_f1_macro", ascending=False).to_csv(out_dir / "lite_joint_kd_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "lite_joint_kd_report.json").write_text(json.dumps(to_jsonable({"rows": rows}), indent=2, ensure_ascii=False), encoding="utf-8")
    release_memory("after_lite_joint_phase")
    return rows


def load_result_json(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def build_comparison_summary(
    full_result: Optional[Dict[str, Any]],
    distilled_result: Optional[Dict[str, Any]],
    lite_rows: List[Dict[str, Any]],
    lite_select_mode: str = "best_f1",
    fixed_top_m: Optional[int] = None,
    fixed_d_lite: Optional[int] = None,
    fixed_lambda_emb: Optional[float] = None,
) -> Dict[str, Any]:
    full_metrics = (full_result or {}).get("test_metrics", {}) if full_result else {}
    dist_metrics = (distilled_result or {}).get("test_metrics", {}) if distilled_result else {}
    full_params = ((full_result or {}).get("params", {}) if full_result else {}) or {}
    dist_params = ((distilled_result or {}).get("params", {}) if distilled_result else {}) or {}
    full_flops = ((full_result or {}).get("flops_current", {}) if full_result else {}) or {}
    dist_flops = ((distilled_result or {}).get("flops_current", {}) if distilled_result else {}) or {}

    lite_pick = None
    if lite_rows:
        if lite_select_mode == "fixed_top_m" and fixed_top_m is not None:
            for r in lite_rows:
                if int(r.get("top_m", -1)) == int(fixed_top_m):
                    lite_pick = r
                    break
        if lite_select_mode == "fixed_config" and fixed_d_lite is not None and fixed_lambda_emb is not None:
            for r in lite_rows:
                if int(r.get("d_lite", -1)) == int(fixed_d_lite) and abs(float(r.get("lambda_emb", -999.0)) - float(fixed_lambda_emb)) < 1e-12:
                    lite_pick = r
                    break
        if lite_pick is None:
            lite_pick = sorted(
                lite_rows,
                key=lambda x: (maybe_float(x.get("test_f1_macro")) if maybe_float(x.get("test_f1_macro")) is not None else -1.0),
                reverse=True,
            )[0]

    lite_metrics = {
        "accuracy": maybe_float((lite_pick or {}).get("test_accuracy")),
        "f1_macro": maybe_float((lite_pick or {}).get("test_f1_macro")),
        "loss": maybe_float((lite_pick or {}).get("test_loss")),
    }
    lite_params_total = maybe_float((lite_pick or {}).get("lite_params_total"))
    if lite_params_total is None:
        lite_params_total = maybe_float((lite_pick or {}).get("deploy_params_total"))
    lite_flops_forward = maybe_float((lite_pick or {}).get("lite_forward_flops_per_batch"))
    if lite_flops_forward is None:
        lite_flops_forward = maybe_float((lite_pick or {}).get("deploy_forward_flops_per_batch"))

    full_f1 = maybe_float(full_metrics.get("f1_macro"))
    dist_f1 = maybe_float(dist_metrics.get("f1_macro"))
    lite_f1 = maybe_float(lite_metrics.get("f1_macro"))
    full_params_total = maybe_float(full_params.get("total"))
    dist_params_total = maybe_float(dist_params.get("total"))
    full_flops_forward = maybe_float(full_flops.get("forward_flops_per_batch"))
    dist_flops_forward = maybe_float(dist_flops.get("forward_flops_per_batch"))

    summary = {
        "full": {
            "metrics": full_metrics,
            "params_total": full_params_total,
            "forward_flops_per_batch": full_flops_forward,
            "f1_per_million_params": safe_div(full_f1, safe_div(full_params_total, 1e6) if full_params_total else None),
            "f1_per_gflop": safe_div(full_f1, safe_div(full_flops_forward, 1e9) if full_flops_forward else None),
        },
        "distilled": {
            "metrics": dist_metrics,
            "params_total": dist_params_total,
            "forward_flops_per_batch": dist_flops_forward,
            "f1_per_million_params": safe_div(dist_f1, safe_div(dist_params_total, 1e6) if dist_params_total else None),
            "f1_per_gflop": safe_div(dist_f1, safe_div(dist_flops_forward, 1e9) if dist_flops_forward else None),
        },
        "lite": {
            "model_variant": (lite_pick or {}).get("model_variant"),
            "lite_variant_name": (lite_pick or {}).get("lite_variant_name"),
            "selected_top_m": (lite_pick or {}).get("top_m"),
            "selected_kept_paths": (lite_pick or {}).get("kept_paths"),
            "selected_d_lite": (lite_pick or {}).get("d_lite"),
            "selected_lambda_emb": (lite_pick or {}).get("lambda_emb"),
            "selected_ckpt_path": (lite_pick or {}).get("lite_ckpt_path"),
            "metrics": lite_metrics,
            "params_total": lite_params_total,
            "forward_flops_per_batch": lite_flops_forward,
            "f1_per_million_params": safe_div(lite_f1, safe_div(lite_params_total, 1e6) if lite_params_total else None),
            "f1_per_gflop": safe_div(lite_f1, safe_div(lite_flops_forward, 1e9) if lite_flops_forward else None),
        },
    }

    summary["comparison"] = {
        "ratio_distilled_vs_full": {
            "params_total": safe_div(dist_params_total, full_params_total),
            "forward_flops_per_batch": safe_div(dist_flops_forward, full_flops_forward),
        },
        "metrics_delta_distilled_minus_full": {
            "accuracy": maybe_float(dist_metrics.get("accuracy")) - maybe_float(full_metrics.get("accuracy")) if maybe_float(dist_metrics.get("accuracy")) is not None and maybe_float(full_metrics.get("accuracy")) is not None else None,
            "f1_macro": dist_f1 - full_f1 if dist_f1 is not None and full_f1 is not None else None,
            "loss": maybe_float(dist_metrics.get("loss")) - maybe_float(full_metrics.get("loss")) if maybe_float(dist_metrics.get("loss")) is not None and maybe_float(full_metrics.get("loss")) is not None else None,
        },
        "metrics_delta_lite_minus_distilled": {
            "accuracy": maybe_float(lite_metrics.get("accuracy")) - maybe_float(dist_metrics.get("accuracy")) if maybe_float(lite_metrics.get("accuracy")) is not None and maybe_float(dist_metrics.get("accuracy")) is not None else None,
            "f1_macro": lite_f1 - dist_f1 if lite_f1 is not None and dist_f1 is not None else None,
            "loss": maybe_float(lite_metrics.get("loss")) - maybe_float(dist_metrics.get("loss")) if maybe_float(lite_metrics.get("loss")) is not None and maybe_float(dist_metrics.get("loss")) is not None else None,
        },
        "ratio_lite_vs_distilled": {
            "params_total": safe_div(lite_params_total, dist_params_total),
            "forward_flops_per_batch": safe_div(lite_flops_forward, dist_flops_forward),
        },
        "ratio_lite_vs_full": {
            "params_total": safe_div(lite_params_total, full_params_total),
            "forward_flops_per_batch": safe_div(lite_flops_forward, full_flops_forward),
        },
    }
    return summary


def main() -> None:
    cfg = build_cfg(USER_SETTINGS)
    set_seed(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_root = ensure_run_root(cfg)
    phase0_dir = run_root / "phase0_full"
    phase1_dir = run_root / "phase1_ngi"
    phase2_dir = run_root / "phase2_ptgd_spec"
    phase3_dir = run_root / "phase3_distilled"
    phase4_dir = run_root / "phase4_lite"
    phase4_joint_dir = run_root / "phase4_lite_joint_kd"
    for d in (phase0_dir, phase1_dir, phase2_dir, phase3_dir, phase4_dir, phase4_joint_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_stage_a_ckpt = Path(cfg.phase0_full_stage_a_ckpt_path) if cfg.phase0_full_stage_a_ckpt_path else None
    full_stage_b_ckpt = Path(cfg.phase0_full_ckpt_path) if cfg.phase0_full_ckpt_path else None
    full_stage_a_ckpt = validate_optional_artifact(
        full_stage_a_ckpt,
        "phase0 full stage-A checkpoint",
        must_exist=cfg.skip_phase0_train_if_ckpt_provided,
    )
    full_stage_b_ckpt = validate_optional_artifact(
        full_stage_b_ckpt,
        "phase0 full stage-B checkpoint",
        must_exist=cfg.skip_phase0_train_if_ckpt_provided,
    )
    phase0_result = None
    phase3_result = None
    if full_stage_b_ckpt is None or not cfg.skip_phase0_train_if_ckpt_provided:
        set_seed(cfg.seed, deterministic=True)
        phase0_result = run_single_experiment(cfg.phase0_name, None, build_ssl_run_cfg(cfg, enable_embedding_distill=False), phase0_dir, device)
        (phase0_dir / "result.json").write_text(json.dumps(to_jsonable(phase0_result), indent=2, ensure_ascii=False), encoding="utf-8")
        full_stage_a_ckpt = Path(phase0_result["checkpoints"]["best_stage_a_val_f1"])
        full_stage_b_ckpt = Path(phase0_result["checkpoints"]["best_stage_b_val_f1"])
        release_memory("after_phase0_full_train")
    else:
        phase0_result = load_result_json(phase0_dir / "result.json") or load_result_json(phase0_dir / cfg.phase0_name / "result.json")
    if full_stage_b_ckpt is None:
        raise RuntimeError("Missing full checkpoint")
    if cfg.enable_embedding_distill_phase3 and (full_stage_a_ckpt is None or not full_stage_a_ckpt.exists()):
        raise RuntimeError(f"Missing full stage-A checkpoint needed by phase3 embedding distillation: {full_stage_a_ckpt}")
    if not full_stage_b_ckpt.exists():
        raise RuntimeError(f"Missing full stage-B checkpoint needed by phase3: {full_stage_b_ckpt}")

    ngi_csv = None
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
    if (ngi_csv is None or not ngi_csv.exists()) and full_stage_b_ckpt is not None:
        candidate_dirs = [
            full_stage_b_ckpt.parent,
            full_stage_b_ckpt.parent.parent,
            full_stage_b_ckpt.parent / cfg.phase0_name,
        ]
        for base in candidate_dirs:
            cand = base / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"
            if cand.exists():
                ngi_csv = cand
                break
    if ngi_csv is None or not ngi_csv.exists():
        searched = [
            str(phase0_dir / cfg.phase0_name / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"),
        ]
        if full_stage_b_ckpt is not None:
            searched.extend([
                str(full_stage_b_ckpt.parent / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"),
                str(full_stage_b_ckpt.parent.parent / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"),
                str(full_stage_b_ckpt.parent / cfg.phase0_name / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"),
            ])
        raise FileNotFoundError("Cannot locate NGI csv from phase0. Searched: " + " | ".join(searched))
    (phase1_dir / "ngi_source.txt").write_text(str(ngi_csv), encoding="utf-8")

    ptgd_spec = Path(cfg.phase2_ptgd_spec_path) if cfg.phase2_ptgd_spec_path else None
    ptgd_spec = validate_optional_artifact(
        ptgd_spec,
        "phase2 PTG-d spec",
        must_exist=cfg.skip_phase2_build_if_spec_provided,
    )
    if ptgd_spec is None or not cfg.skip_phase2_build_if_spec_provided:
        ptgd_spec, ptgd_summary = build_ptgd_from_ngi(cfg, ngi_csv, phase2_dir)
        meta = {"ptgd_spec": str(ptgd_spec), "ptgd_summary": str(ptgd_summary)}
        (phase2_dir / "ptgd_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        release_memory("after_phase2_ptgd_build")
    if ptgd_spec is None:
        raise RuntimeError("Missing PTG-d spec")
    if not ptgd_spec.exists():
        raise RuntimeError(f"Missing PTG-d spec: {ptgd_spec}")

    distilled_ckpt = Path(cfg.phase3_distilled_ckpt_path) if cfg.phase3_distilled_ckpt_path else None
    distilled_ckpt = validate_optional_artifact(
        distilled_ckpt,
        "phase3 distilled checkpoint",
        must_exist=cfg.skip_phase3_train_if_ckpt_provided,
    )
    if distilled_ckpt is None or not cfg.skip_phase3_train_if_ckpt_provided:
        set_seed(cfg.seed, deterministic=True)
        phase3_run_cfg = build_phase3_ssl_run_cfg(cfg, phase3_dir)
        phase3_result = run_single_experiment(
            cfg.phase3_name,
            str(ptgd_spec),
            phase3_run_cfg,
            phase3_dir,
            device,
            teacher_stage_a_ckpt=full_stage_a_ckpt,
            teacher_stage_b_ckpt=full_stage_b_ckpt,
            init_student_ckpt=full_stage_b_ckpt,
        )
        (phase3_dir / "result.json").write_text(json.dumps(to_jsonable(phase3_result), indent=2, ensure_ascii=False), encoding="utf-8")
        distilled_ckpt = Path(phase3_result["checkpoints"]["best_stage_b_val_f1"])
        release_memory("after_phase3_distilled_train")
    else:
        phase3_result = load_result_json(phase3_dir / "result.json") or load_result_json(phase3_dir / cfg.phase3_name / "result.json")
    if distilled_ckpt is None:
        raise RuntimeError("Missing distilled checkpoint")

    train_ds, train_loader, val_loader, test_loader, num_classes = build_distilled_dataloaders(cfg, str(ptgd_spec))
    distilled_teacher = load_distilled_teacher_model(cfg, train_ds, num_classes, device, distilled_ckpt)
    rows: List[Dict[str, Any]] = []
    if cfg.lite_phase_mode in ("joint_kd", "both"):
        set_seed(cfg.seed, deterministic=True)
        rows.extend(
            run_lite_joint_phase(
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

    if cfg.lite_phase_mode in ("path_pruning_old", "both"):
        gate_mean = compute_mean_gate_weights(distilled_teacher, train_loader, device)
        ngi_cov = compute_ngi_coverage(ngi_csv, train_ds)
        flops = compute_expert_flops(cfg, train_ds)
        score_map = compute_path_scores(gate_mean, ngi_cov, flops, cfg)
        pd.DataFrame([{"expert_name": k, **v} for k, v in score_map.items()]).sort_values("score", ascending=False).to_csv(
            phase4_dir / "expert_path_scores.csv", index=False, encoding="utf-8-sig"
        )
        legacy_rows: List[Dict[str, Any]] = []
        reports: Dict[str, Any] = {}
        for m in cfg.top_m_list:
            set_seed(cfg.seed, deterministic=True)
            spec_obj = build_path_spec(cfg, score_map, int(m), str(ptgd_spec), phase4_dir)
            lite_ckpt_path = phase4_dir / f"lite_topm_{int(m)}.pth"
            res = train_lite_path_one(
                cfg,
                list(spec_obj["kept_paths"]),
                train_loader,
                val_loader,
                test_loader,
                distilled_teacher,
                device,
                num_classes,
                expert_forward_flops_per_packet=flops,
                ckpt_out_path=lite_ckpt_path,
            )
            tm = res.get("test_metrics", {})
            legacy_row = {
                "model_variant": "path_pruning_old",
                "top_m": int(m),
                "kept_paths": "|".join(spec_obj["kept_paths"]),
                "best_val_f1_macro": res.get("best_val_f1_macro"),
                "test_f1_macro": tm.get("f1_macro"),
                "test_accuracy": tm.get("accuracy"),
                "test_loss": tm.get("loss"),
                "lite_params_total": res.get("lite_params_total"),
                "lite_head_params_total": res.get("lite_head_params_total"),
                "lite_forward_flops_per_batch": res.get("lite_forward_flops_per_batch"),
                "lite_train_flops_per_batch": res.get("lite_train_flops_per_batch"),
            }
            legacy_rows.append(legacy_row)
            rows.append(legacy_row)
            reports[f"topm_{m}"] = {"path_spec": spec_obj, "result": res}
            release_memory(f"after_topm_{m}")
        pd.DataFrame(legacy_rows).sort_values("test_f1_macro", ascending=False).to_csv(phase4_dir / "lite_path_summary.csv", index=False, encoding="utf-8-sig")
        (phase4_dir / "lite_path_report.json").write_text(json.dumps(to_jsonable(reports), indent=2, ensure_ascii=False), encoding="utf-8")

    lite_all_summary_path = run_root / "lite_summary_all.csv"
    pd.DataFrame(rows).sort_values("test_f1_macro", ascending=False).to_csv(lite_all_summary_path, index=False, encoding="utf-8-sig")

    comp = build_comparison_summary(
        full_result=phase0_result,
        distilled_result=phase3_result,
        lite_rows=rows,
        lite_select_mode=cfg.lite_select_mode,
        fixed_top_m=None,
        fixed_d_lite=cfg.fixed_lite_d_lite,
        fixed_lambda_emb=cfg.fixed_lite_lambda_emb,
    )
    (run_root / "comparison_summary.json").write_text(json.dumps(to_jsonable(comp), indent=2, ensure_ascii=False), encoding="utf-8")
    comp_rows = [
        {
            "model": "full",
            "lite_variant_name": None,
            "accuracy": maybe_float(comp.get("full", {}).get("metrics", {}).get("accuracy")),
            "f1_macro": maybe_float(comp.get("full", {}).get("metrics", {}).get("f1_macro")),
            "loss": maybe_float(comp.get("full", {}).get("metrics", {}).get("loss")),
            "params_total": maybe_float(comp.get("full", {}).get("params_total")),
            "forward_flops_per_batch": maybe_float(comp.get("full", {}).get("forward_flops_per_batch")),
            "f1_per_million_params": maybe_float(comp.get("full", {}).get("f1_per_million_params")),
            "f1_per_gflop": maybe_float(comp.get("full", {}).get("f1_per_gflop")),
        },
        {
            "model": "distilled",
            "lite_variant_name": None,
            "accuracy": maybe_float(comp.get("distilled", {}).get("metrics", {}).get("accuracy")),
            "f1_macro": maybe_float(comp.get("distilled", {}).get("metrics", {}).get("f1_macro")),
            "loss": maybe_float(comp.get("distilled", {}).get("metrics", {}).get("loss")),
            "params_total": maybe_float(comp.get("distilled", {}).get("params_total")),
            "forward_flops_per_batch": maybe_float(comp.get("distilled", {}).get("forward_flops_per_batch")),
            "f1_per_million_params": maybe_float(comp.get("distilled", {}).get("f1_per_million_params")),
            "f1_per_gflop": maybe_float(comp.get("distilled", {}).get("f1_per_gflop")),
        },
        {
            "model": "lite",
            "lite_variant_name": comp.get("lite", {}).get("lite_variant_name"),
            "accuracy": maybe_float(comp.get("lite", {}).get("metrics", {}).get("accuracy")),
            "f1_macro": maybe_float(comp.get("lite", {}).get("metrics", {}).get("f1_macro")),
            "loss": maybe_float(comp.get("lite", {}).get("metrics", {}).get("loss")),
            "params_total": maybe_float(comp.get("lite", {}).get("params_total")),
            "forward_flops_per_batch": maybe_float(comp.get("lite", {}).get("forward_flops_per_batch")),
            "f1_per_million_params": maybe_float(comp.get("lite", {}).get("f1_per_million_params")),
            "f1_per_gflop": maybe_float(comp.get("lite", {}).get("f1_per_gflop")),
        },
    ]
    pd.DataFrame(comp_rows).to_csv(run_root / "comparison_summary.csv", index=False, encoding="utf-8-sig")

    final_obj = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_root": str(run_root),
        "config": asdict(cfg),
        "artifacts": {
            "phase0_full_ckpt": str(full_stage_b_ckpt),
            "phase1_ngi_csv": str(ngi_csv),
            "phase2_ptgd_spec": str(ptgd_spec),
            "phase3_distilled_ckpt": str(distilled_ckpt),
            "phase4_lite_joint_kd_summary": str(phase4_joint_dir / "lite_joint_kd_summary.csv"),
            "phase4_lite_joint_kd_report": str(phase4_joint_dir / "lite_joint_kd_report.json"),
            "phase4_legacy_path_summary": str(phase4_dir / "lite_path_summary.csv"),
            "lite_summary_all": str(lite_all_summary_path),
            "comparison_summary_json": str(run_root / "comparison_summary.json"),
            "comparison_summary_csv": str(run_root / "comparison_summary.csv"),
        },
    }
    (run_root / "summary_all.json").write_text(json.dumps(to_jsonable(final_obj), indent=2, ensure_ascii=False), encoding="utf-8")
    del distilled_teacher
    del train_loader
    del val_loader
    del test_loader
    del train_ds
    release_memory("after_pipeline_all")
    print("[done] run_root:", run_root)


if __name__ == "__main__":
    main()
