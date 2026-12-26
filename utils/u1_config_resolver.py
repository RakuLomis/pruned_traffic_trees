from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from utils.dataset_quality import sha256_file


DEFAULT_U1_CONFIG_PATH = Path("configs/unified_cross_dataset_u1_config.yaml")


def _file_meta(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return {"path": p.as_posix(), "exists": False}
    return {
        "path": p.as_posix(),
        "exists": True,
        "size_bytes": int(p.stat().st_size),
        "sha256": sha256_file(p),
    }


def _dedupe_strings(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in items:
        val = str(raw).strip()
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(val)
    return out


def resolve_dataset_entry(
    u1_raw: Mapping[str, Any],
    requested_dataset: Optional[str],
) -> Tuple[str, Dict[str, Any]]:
    datasets = u1_raw.get("datasets", {}) or {}
    if not datasets:
        name = str(requested_dataset or "cstnet_tls_1.3_tls_core_v2")
        return name, {}

    if not requested_dataset:
        first_key = next(iter(datasets.keys()))
        return str(first_key), dict(datasets[first_key] or {})

    target = str(requested_dataset).strip()
    if target in datasets:
        return target, dict(datasets[target] or {})

    target_lower = target.lower()
    for canonical_key, entry in datasets.items():
        entry_dict = dict(entry or {})
        aliases = [str(a).strip().lower() for a in (entry_dict.get("aliases") or [])]
        if str(canonical_key).lower() == target_lower or target_lower in aliases:
            return str(canonical_key), entry_dict

    return target, {}


def _resolve_portable_view_artifact(
    view_dir: Path,
    manifest: Mapping[str, Any],
    *,
    path_key: str,
    filename_key: str,
    default_filename: str,
    fingerprint_key: Optional[str] = None,
) -> Optional[Path]:
    candidates: List[Path] = []
    explicit_filename = manifest.get(filename_key)
    if explicit_filename:
        candidates.append(view_dir / str(explicit_filename))
    candidates.append(view_dir / default_filename)
    recorded_path = manifest.get(path_key)
    if recorded_path:
        rp = Path(str(recorded_path))
        candidates.append(view_dir / rp.name)
        candidates.append(rp)

    chosen: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break

    if chosen is not None and fingerprint_key:
        fp_info = manifest.get(fingerprint_key) or {}
        expected_sha = fp_info.get("sha256") if isinstance(fp_info, Mapping) else None
        if expected_sha:
            actual_sha = sha256_file(chosen)
            if actual_sha != str(expected_sha):
                raise ValueError(
                    f"View artifact SHA-256 mismatch for {chosen}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
    return chosen


def load_u1_yaml(u1_config_path: Path | str = DEFAULT_U1_CONFIG_PATH) -> Dict[str, Any]:
    path = Path(u1_config_path)
    if not path.is_file():
        raise FileNotFoundError(f"U1 config YAML not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid U1 YAML root object in {path}")
    return payload


def resolve_u1_settings(
    *,
    u1_config_path: Path | str = DEFAULT_U1_CONFIG_PATH,
    dataset_name: Optional[str] = None,
    view_id_override: Optional[str] = None,
    data_root_override: Optional[Path | str] = None,
    view_dir_override: Optional[Path | str] = None,
    ready_cache_root_override: Optional[Path | str] = None,
    ready_cache_path_override: Optional[Path | str] = None,
    output_root_override: Optional[Path | str] = None,
    field_config_override: Optional[Path | str] = None,
    vocab_path_override: Optional[Path | str] = None,
    dataset_backend_override: Optional[str] = None,
    require_audit_override: Optional[bool] = None,
    allow_missing_view_manifest: bool = False,
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve `unified_cross_dataset_u1_config.yaml` + D2 manifest into unified E2E settings."""
    u1_path = Path(u1_config_path)
    u1 = load_u1_yaml(u1_path)

    paths_cfg = dict(u1.get("paths") or {})
    model_cfg = dict(u1.get("model") or {})
    fields_cfg = dict(u1.get("fields") or {})
    stage_a_cfg = dict(u1.get("stage_a") or {})
    ssl_obj_cfg = dict(stage_a_cfg.get("ssl_objective") or {})
    stage_b_cfg = dict(u1.get("stage_b") or {})
    comp_cfg = dict(u1.get("compression") or {})
    lite_cfg = dict(comp_cfg.get("lite") or {})
    sparse_cfg = dict(u1.get("sparse_execution") or {})
    data_cfg = dict(u1.get("data") or {})
    runtime_cfg = dict(u1.get("runtime") or {})
    mem_guard_cfg = dict(runtime_cfg.get("memory_guard") or {})
    watchdog_cfg = dict(runtime_cfg.get("watchdog") or {})

    canonical_dataset, ds_entry = resolve_dataset_entry(u1, dataset_name)
    view_id = str(view_id_override or model_cfg.get("view", "D2"))

    env_data_root = os.environ.get("PTT_DATA_ROOT")
    env_ready_root = os.environ.get("PTT_READY_CACHE_ROOT")
    env_output_root = os.environ.get("PTT_OUTPUT_ROOT")

    raw_data_root = (
        data_root_override
        or env_data_root
        or ds_entry.get("root_path")
        or paths_cfg.get("data_root", "./data/processed")
    )
    data_root = Path(str(raw_data_root))

    if view_dir_override is not None:
        view_dir = Path(str(view_dir_override))
    elif data_root_override is not None or env_data_root:
        view_dir = data_root / "reports" / f"{canonical_dataset}_ablation_views"
    elif ds_entry.get("view_dir"):
        view_dir = Path(str(ds_entry["view_dir"]))
    else:
        views_root = Path(str(paths_cfg.get("views_root", data_root / "reports")))
        view_dir = views_root / f"{canonical_dataset}_ablation_views"

    if ready_cache_root_override is not None:
        ready_cache_root = Path(str(ready_cache_root_override))
    elif env_ready_root:
        ready_cache_root = Path(env_ready_root)
    elif data_root_override is not None or env_data_root:
        ready_cache_root = data_root / "model_ready_cache"
    else:
        ready_cache_root = Path(
            str(paths_cfg.get("model_ready_cache_root", data_root / "model_ready_cache"))
        )

    output_root = Path(
        str(
            output_root_override
            or env_output_root
            or paths_cfg.get("output_root", "./outputs")
        )
    )
    default_field_config = Path(
        str(
            field_config_override
            or paths_cfg.get("field_config_path", "./Data/fields_embedding_configs_v1.yaml")
        )
    )

    require_audit = (
        bool(require_audit_override)
        if require_audit_override is not None
        else bool(data_cfg.get("require_data_quality_audit", True))
    )

    manifest_path = view_dir / f"{view_id}_manifest.json"
    view_manifest: Optional[Dict[str, Any]] = None
    include_field_names: Optional[List[str]] = None
    include_label_names: Optional[List[str]] = None
    resolved_vocab_path: Optional[str] = (
        Path(str(vocab_path_override)).as_posix() if vocab_path_override else None
    )
    resolved_field_config_path: str = default_field_config.as_posix()
    resolved_audit_path: Optional[str] = None

    if manifest_path.is_file():
        view_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        include_field_names = [str(f) for f in (view_manifest.get("include_field_names") or [])]
        include_label_names = [str(l) for l in (view_manifest.get("include_label_names") or [])]
        resolved_audit_path = manifest_path.as_posix()

        if resolved_vocab_path is None:
            portable_vocab = _resolve_portable_view_artifact(
                view_dir,
                view_manifest,
                path_key="vocab_path",
                filename_key="vocab_filename",
                default_filename=f"{view_id}_vocabs.yaml",
                fingerprint_key="vocabulary_fingerprint",
            )
            if portable_vocab is not None:
                resolved_vocab_path = portable_vocab.as_posix()
            elif view_manifest.get("vocab_path"):
                resolved_vocab_path = str(view_manifest["vocab_path"])

        if field_config_override is None:
            portable_cfg = _resolve_portable_view_artifact(
                view_dir,
                view_manifest,
                path_key="field_config_path",
                filename_key="field_config_filename",
                default_filename=f"{view_id}_field_config.yaml",
                fingerprint_key="field_config_fingerprint",
            )
            if portable_cfg is not None:
                resolved_field_config_path = portable_cfg.as_posix()
    elif require_audit and not allow_missing_view_manifest:
        raise FileNotFoundError(
            f"Required {view_id} view manifest not found at '{manifest_path.as_posix()}'. "
            f"Update `paths:` in '{u1_path.as_posix()}', pass `--data-root` / `--view-dir`, "
            "or generate views via `prepare_tls_core_ablation_views.py`."
        )
    else:
        matrix_cfg_rel = ds_entry.get("matrix_config")
        if matrix_cfg_rel and Path(str(matrix_cfg_rel)).is_file():
            matrix_obj = yaml.safe_load(Path(str(matrix_cfg_rel)).read_text(encoding="utf-8")) or {}
            view_spec = (matrix_obj.get("views") or {}).get(view_id) or {}
            if view_spec.get("labels") == "common_23" and matrix_obj.get("common_23_labels"):
                include_label_names = sorted(str(x) for x in matrix_obj["common_23_labels"])

    common_drops = [str(x) for x in (fields_cfg.get("common_drop_fields") or [])]
    ds_drops_map = dict(fields_cfg.get("dataset_drop_fields") or {})
    ds_drops = [
        str(x)
        for x in (
            ds_drops_map.get(canonical_dataset)
            or ds_drops_map.get(str(dataset_name or ""), [])
            or []
        )
    ]
    merged_drop_fields = _dedupe_strings([*common_drops, *ds_drops])

    raw_layer_pairs = ssl_obj_cfg.get("layer_pairs")
    layer_pairs: Optional[List[Dict[str, Any]]] = None
    if raw_layer_pairs is not None:
        layer_pairs = [
            {
                "experts": [str(e) for e in pair["experts"]],
                "weight": float(pair.get("weight", 0.2)),
                "min_valid_flows": int(pair.get("min_valid_flows", 2)),
                "presence_scope": str(pair.get("presence_scope", "independent_flow")),
                "loss_mode": str(pair.get("loss_mode", "flow_nt_xent")),
                "weight_schedule": str(pair.get("weight_schedule", "constant")),
                "warmup_epochs": int(pair.get("warmup_epochs", 1)),
            }
            for pair in raw_layer_pairs
        ]

    dataset_kd_map = dict(lite_cfg.get("dataset_kd_alpha") or {})
    resolved_kd_alpha = float(
        ds_entry.get(
            "lite_kd_alpha",
            dataset_kd_map.get(
                canonical_dataset,
                lite_cfg.get("default_kd_alpha", 0.10),
            ),
        )
    )
    default_d_lite = int(lite_cfg.get("d_lite", 20))
    default_lambda_emb = float(lite_cfg.get("lambda_emb", 0.0))
    d_lite_candidates = [int(x) for x in (lite_cfg.get("d_lite_candidates") or [default_d_lite])]
    lambda_emb_candidates = [
        float(x) for x in (lite_cfg.get("lambda_emb_candidates") or [default_lambda_emb])
    ]

    dataset_backend = str(dataset_backend_override or data_cfg.get("backend", "npz")).strip().lower()

    settings: Dict[str, Any] = {
        "dataset_name": canonical_dataset,
        "root_path": data_root.as_posix(),
        "config_path": resolved_field_config_path,
        "vocab_path_override": resolved_vocab_path,
        "include_field_names": include_field_names,
        "include_label_names": include_label_names,
        "dataset_backend": dataset_backend,
        "model_ready_cache_path": (
            Path(str(ready_cache_path_override)).as_posix()
            if ready_cache_path_override
            else None
        ),
        "model_ready_cache_root": ready_cache_root.as_posix(),
        "model_ready_cache_policy": str(data_cfg.get("cache_policy", "require")),
        "packet_selection_policy": str(data_cfg.get("packet_selection_policy", "first_n")),
        "model_ready_num_workers": None,
        "model_ready_static_batch_cache_size": 4,
        "model_ready_share_memory": True,
        "data_quality_audit_path": resolved_audit_path,
        "require_data_quality_audit": require_audit,
        "require_clean_worktree": False,
        "output_root": output_root.as_posix(),
        "resume_run_dir": None,
        "phase0_full_ckpt_path": None,
        "phase0_full_stage_a_ckpt_path": None,
        "phase0_ngi_csv_path": None,
        "phase2_ptgd_spec_path": None,
        "phase3_distilled_ckpt_path": None,
        "phase0_name": "phase0_sparse_full",
        "phase3_name": "phase3_sparse_distilled",
        "skip_phase0_train_if_ckpt_provided": True,
        "skip_phase2_build_if_spec_provided": True,
        "skip_phase3_train_if_ckpt_provided": True,
        # Model & PTG-D topology defaults (paper main table)
        "topk_per_expert": int(comp_cfg.get("topk_per_expert", 5)),
        "plusk_backbone_ancestors": bool(comp_cfg.get("plusk_backbone_ancestors", True)),
        "remove_root": bool(comp_cfg.get("remove_root", True)),
        "keep_sink": bool(comp_cfg.get("keep_sink", model_cfg.get("enable_virtual_sink", True))),
        "sink_name": str(model_cfg.get("sink_name", "__VIRTUAL_SINK__")),
        "enabled_layers": [str(x) for x in (model_cfg.get("enabled_layers") or ["ip", "tcp", "tls"])],
        "use_ip_address": bool(model_cfg.get("use_ip_address", False)),
        "use_mac_address": bool(model_cfg.get("use_mac_address", False)),
        "use_port": bool(model_cfg.get("use_port", False)),
        "teacher_hidden_dim": int(comp_cfg.get("teacher_hidden_dim", 128)),
        "student_hidden_dim": int(comp_cfg.get("student_hidden_dim", 32)),
        "num_heads": int(comp_cfg.get("num_heads", 4)),
        "dropout_rate": float(comp_cfg.get("dropout_rate", 0.1)),
        # Stage A & Stage B training contract (U1)
        "stage_a_epochs": int(stage_a_cfg.get("epochs", 100)),
        "stage_b_epochs": int(stage_b_cfg.get("epochs", 100)),
        "eval_every_n_epochs": int(stage_b_cfg.get("eval_every_n_epochs", 1)),
        "stage_a_selection_policy": str(stage_a_cfg.get("selection_policy", "fixed_last")),
        "ssl_objective_version": str(
            stage_a_cfg.get("ssl_objective_version", "ssl_fixed_last_flow_presence_v3")
        ),
        "stage_a_lr": float(stage_a_cfg.get("learning_rate", 1e-3)),
        "stage_a2_lr_factor": float(stage_a_cfg.get("stage_a2_lr_factor", 0.05)),
        "stage_a_weight_decay": float(stage_a_cfg.get("weight_decay", 1e-4)),
        "stage_b_lr": float(stage_b_cfg.get("learning_rate", 5e-4)),
        "stage_b_weight_decay": float(stage_b_cfg.get("weight_decay", 1e-4)),
        "warmup_epochs_self": int(stage_a_cfg.get("warmup_epochs_self", 1)),
        "warmup_epochs_proj": int(stage_a_cfg.get("warmup_epochs_proj", 1)),
        "joint_distill_epochs": int(stage_a_cfg.get("joint_distill_epochs", 1)),
        "temperature": float(ssl_obj_cfg.get("temperature", 0.2)),
        "lambda_inst": float(ssl_obj_cfg.get("instance_weight", 1.0)),
        "lambda_layer": float(
            layer_pairs[0]["weight"] if layer_pairs else ssl_obj_cfg.get("layer_weight", 0.2)
        ),
        "enable_layer_consistency": str(
            ssl_obj_cfg.get("layer_consistency_mode", "flow_presence")
        ).lower()
        != "off",
        "layer_consistency_mode": str(ssl_obj_cfg.get("layer_consistency_mode", "flow_presence")),
        "layer_min_valid_flows": int(
            layer_pairs[0]["min_valid_flows"] if layer_pairs else 2
        ),
        "stage_a_layer_pairs": layer_pairs,
        "ssl_mask_semantics": str(ssl_obj_cfg.get("mask_semantics", "zero_legacy")),
        "mask_ratio": float(ssl_obj_cfg.get("mask_ratio", 0.30)),
        "enable_sink_edge_drop": bool(ssl_obj_cfg.get("enable_sink_edge_drop", True)),
        "sink_drop_prob": float(ssl_obj_cfg.get("sink_drop_prob", 0.10)),
        "flow_pool_mode": str(model_cfg.get("flow_pool_mode", "max")),
        # PTT-v2 (PTGAMoEv2-aligned) representation, PTG, salience & readout switches
        "counter_mode": str(data_cfg.get("counter_mode", model_cfg.get("counter_mode", "legacy_raw"))),
        "numerical_mode": str(data_cfg.get("numerical_mode", model_cfg.get("numerical_mode", "legacy_bn"))),
        "ptg_root_mode": str(model_cfg.get("ptg_root_mode", "legacy_global_root")),
        "sink_in_readout": bool(model_cfg.get("sink_in_readout", True)),
        "enforce_physical_only_batch": bool(model_cfg.get("enforce_physical_only_batch", False)),
        "optimizer_no_decay_gates": bool(stage_b_cfg.get("optimizer_no_decay_gates", False)),
        "stage_b_gate_lr_multiplier": float(stage_b_cfg.get("gate_lr_multiplier", 1.0)),
        "field_gate_entropy_weight": float(stage_b_cfg.get("field_gate_entropy_weight", 0.0)),
        "ngi_salience_mode": str(comp_cfg.get("ngi_salience_mode", "legacy_all_sigmoid")),
        "ngi_temperature": float(comp_cfg.get("ngi_temperature", 0.2)),
        "router_z_weight": float(stage_b_cfg.get("router_z_weight", 0.0)),
        "router_floor_weight": float(stage_b_cfg.get("router_floor_weight", 0.0)),
        "router_floor_tau": float(stage_b_cfg.get("router_floor_tau", 0.25)),
        "flow_readout_mode": str(model_cfg.get("flow_readout_mode", "legacy_mean_logits")),
        "prune_unused_field_embedders": bool(model_cfg.get("prune_unused_field_embedders", False)),
        "flow_loss_mode": str(stage_b_cfg.get("flow_loss_mode", "ce")),
        "focal_gamma": float(stage_b_cfg.get("focal_gamma", 1.5)),
        "informative_packet_aux_weight": float(stage_b_cfg.get("informative_packet_aux_weight", 0.0)),
        "phase3_student_init_mode": str(
            comp_cfg.get("phase3_student_init_mode", "full_channel_projection")
        ),
        "enable_embedding_distill_phase3": bool(
            comp_cfg.get("enable_embedding_distill_phase3", False)
        ),
        "phase3_stage_a_epochs": (
            int(comp_cfg["phase3_stage_a_epochs"])
            if comp_cfg.get("phase3_stage_a_epochs") is not None
            else (
                0
                if str(comp_cfg.get("phase3_student_init_mode", "full_channel_projection"))
                in {"full_channel_projection", "direct"}
                and not bool(comp_cfg.get("enable_embedding_distill_phase3", False))
                else int(stage_a_cfg.get("epochs", 100))
            )
        ),
        "phase3_head_gate_warmup_epochs": (
            int(comp_cfg["phase3_head_gate_warmup_epochs"])
            if comp_cfg.get("phase3_head_gate_warmup_epochs") is not None
            else 0
        ),
        "phase3_stage_b_lr": (
            float(comp_cfg["phase3_stage_b_lr"])
            if comp_cfg.get("phase3_stage_b_lr") is not None
            else None
        ),
        "phase3_kd_alpha": float(comp_cfg.get("phase3_kd_alpha", 0.0)),
        "phase3_kd_temperature": float(comp_cfg.get("phase3_kd_temperature", 2.0)),
        # Data & dynamic working set (U1)
        "enable_flow_centric_batching": bool(data_cfg.get("flow_centric_batching", True)),
        "flow_micro_packets_per_flow": int(data_cfg.get("packets_per_flow", 32)),
        "flow_macro_flows_per_batch": int(data_cfg.get("flows_per_batch", 32)),
        "batch_size": int(data_cfg.get("target_packets_per_device_batch", 1024)),
        "enable_dynamic_flow_working_set": bool(data_cfg.get("dynamic_flow_working_set", True)),
        "target_packets_per_device_batch": int(
            data_cfg.get("target_packets_per_device_batch", 1024)
        ),
        "target_effective_flows_per_update": int(
            data_cfg.get("target_effective_flows_per_update", 32)
        ),
        "min_physical_flows_per_batch": int(data_cfg.get("min_physical_flows_per_batch", 2)),
        "num_workers": int(data_cfg.get("num_workers", 2)),
        "persistent_workers": bool(data_cfg.get("persistent_workers", True)),
        "prefetch_factor": int(data_cfg.get("prefetch_factor", 2)),
        # Runtime & precision (U1)
        "stage_a_training_precision": str(stage_a_cfg.get("training_precision", "bf16")),
        "stage_a_optimizer_impl": str(stage_a_cfg.get("optimizer_impl", "adamw")),
        "stage_a_concat_ssl_views": bool(stage_a_cfg.get("concat_ssl_views", False)),
        "stage_a_concat_compact_dispatch": bool(
            stage_a_cfg.get("concat_compact_dispatch", False)
        ),
        "compact_grouped_dispatch": bool(stage_a_cfg.get("compact_grouped_dispatch", False)),
        "stage_a_telemetry_every_n_epochs": int(
            runtime_cfg.get("stage_a_telemetry_every_n_epochs", 5)
        ),
        "stage_a_telemetry_batches_per_epoch": int(
            runtime_cfg.get("stage_a_telemetry_batches_per_epoch", 1)
        ),
        "stage_a_empty_cache_every_n_epochs": int(
            runtime_cfg.get("stage_a_empty_cache_every_n_epochs", 1)
        ),
        "stage_a_checkpoint_every_n_epochs": int(
            runtime_cfg.get("stage_a_checkpoint_every_n_epochs", 1)
        ),
        "stage_a_keep_recent_checkpoints": int(
            runtime_cfg.get("stage_a_keep_recent_checkpoints", 2)
        ),
        "stage_a_profile_warmup_steps": int(
            runtime_cfg.get("stage_a_profile_warmup_steps", 50)
        ),
        "stage_a_profile_measured_steps": int(
            runtime_cfg.get("stage_a_profile_measured_steps", 200)
        ),
        "stage_a_memory_guard_enabled": bool(mem_guard_cfg.get("enabled", True)),
        "stage_a_reserved_memory_limit_ratio": float(
            mem_guard_cfg.get("reserved_limit_ratio", 0.80)
        ),
        "stage_a_allocated_memory_limit_ratio": float(
            mem_guard_cfg.get("allocated_limit_ratio", 0.70)
        ),
        "stage_a_memory_growth_warmup_steps": int(
            mem_guard_cfg.get("growth_warmup_steps", 128)
        ),
        "stage_a_memory_growth_window_steps": int(
            mem_guard_cfg.get("growth_window_steps", 256)
        ),
        "stage_a_max_allocated_growth_bytes": int(
            mem_guard_cfg.get("max_allocated_growth_bytes", 256 * 1024 * 1024)
        ),
        "stage_a_max_reserved_growth_bytes": int(
            mem_guard_cfg.get("max_reserved_growth_bytes", 1024 * 1024 * 1024)
        ),
        "stage_a_post_cleanup_reserved_limit_bytes": int(
            mem_guard_cfg.get("post_cleanup_reserved_limit_bytes", 1024 * 1024 * 1024)
        ),
        "stage_a_heartbeat_every_n_steps": int(
            watchdog_cfg.get("heartbeat_every_n_steps", 10)
        ),
        "drop_field_names": merged_drop_fields,
        # Phase 4 Lite defaults (paper main table)
        "lite_phase_mode": str(lite_cfg.get("phase_mode", "joint_kd")),
        "lite_joint_d_lite_values": d_lite_candidates,
        "lite_joint_lambda_emb_values": lambda_emb_candidates,
        "lite_variant_name_map": {
            16: "Sparse-Lite-Tiny",
            20: "Sparse-Lite-Balanced",
            28: "Sparse-Lite-Performance",
        },
        "lite_joint_student_init_mode": str(
            lite_cfg.get("student_init_mode", "distilled_channel_projection")
        ),
        "lite_joint_normalize_embeddings": bool(lite_cfg.get("normalize_embeddings", False)),
        "lite_joint_l1_mode": str(lite_cfg.get("l1_mode", "head_only")),
        "lite_joint_l1_epochs": int(lite_cfg.get("l1_epochs", 3)),
        "lite_joint_l1_lr": float(lite_cfg.get("l1_lr", 5e-4)),
        "lite_joint_l1_use_logits_kd": bool(lite_cfg.get("l1_use_logits_kd", False)),
        "lite_joint_l1_kd_alpha": float(lite_cfg.get("l1_kd_alpha", 0.10)),
        "lite_joint_l2_epochs": int(lite_cfg.get("l2_epochs", 100)),
        "lite_joint_l2_lr": float(lite_cfg.get("l2_lr", 2e-4)),
        "lite_joint_kd_alpha": resolved_kd_alpha,
        "lite_joint_kd_temperature": float(lite_cfg.get("kd_temperature", 2.0)),
        "lite_joint_weight_decay": float(lite_cfg.get("weight_decay", 1e-4)),
        "lite_select_mode": "fixed_config",
        "fixed_lite_d_lite": default_d_lite,
        "fixed_lite_lambda_emb": default_lambda_emb,
        "kd_alpha": resolved_kd_alpha,
        "kd_temperature": float(lite_cfg.get("kd_temperature", 2.0)),
        "seed": int(runtime_cfg.get("default_seed", 42)),
        # Sparse runtime execution
        "sparse_mask_mode": str(sparse_cfg.get("mask_mode", "presence_mask")),
        "sparse_dispatch_mode": str(sparse_cfg.get("dispatch_mode", "grouped")),
        "sparse_renormalize_weights": bool(sparse_cfg.get("renormalize_weights", False)),
        "sparse_always_keep_experts": [
            str(x) for x in (sparse_cfg.get("always_keep_experts") or ["ip", "tcp_core"])
        ],
        "sparse_collect_runtime_stats": bool(
            sparse_cfg.get(
                "collect_runtime_stats_train",
                runtime_cfg.get("collect_sparse_runtime_stats", False),
            )
        ),
    }

    if extra_overrides:
        for key, value in extra_overrides.items():
            if value is not None:
                settings[str(key)] = value

    return {
        "profile_id": str(u1.get("profile_id", "U1-Conservative")),
        "schema_version": u1.get("schema_version", 2),
        "u1_config_file": _file_meta(u1_path),
        "dataset_name": canonical_dataset,
        "view_id": view_id,
        "view_dir": view_dir.as_posix(),
        "view_manifest_file": _file_meta(manifest_path if manifest_path.is_file() else None),
        "vocab_file": _file_meta(Path(settings["vocab_path_override"]) if settings.get("vocab_path_override") else None),
        "field_config_file": _file_meta(Path(settings["config_path"])),
        "settings": settings,
    }


def write_stage_config_snapshots(
    run_root: Path | str,
    *,
    resolved_bundle: Mapping[str, Any],
    cfg: Any,
    phase0_run_cfg: Any,
    phase3_run_cfg: Any,
) -> Dict[str, str]:
    """Emit effective per-stage U1 configuration snapshots and SHA-256 fingerprints."""
    root = Path(run_root)
    snap_dir = root / "config_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    settings = dict(resolved_bundle.get("settings") or {})
    sparse_runtime = {
        "sparse_mask_mode": getattr(cfg, "sparse_mask_mode", "presence_mask"),
        "sparse_dispatch_mode": getattr(cfg, "sparse_dispatch_mode", "grouped"),
        "sparse_renormalize_weights": getattr(cfg, "sparse_renormalize_weights", False),
        "sparse_always_keep_experts": list(
            getattr(cfg, "sparse_always_keep_experts", ["ip", "tcp_core"])
        ),
        "sparse_collect_runtime_stats": getattr(cfg, "sparse_collect_runtime_stats", False),
    }

    payloads: Dict[str, Dict[str, Any]] = {
        "u1_resolved_master.json": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "profile_id": resolved_bundle.get("profile_id"),
            "schema_version": resolved_bundle.get("schema_version"),
            "dataset_name": resolved_bundle.get("dataset_name"),
            "view_id": resolved_bundle.get("view_id"),
            "view_dir": resolved_bundle.get("view_dir"),
            "u1_config_file": resolved_bundle.get("u1_config_file"),
            "view_manifest_file": resolved_bundle.get("view_manifest_file"),
            "vocab_file": resolved_bundle.get("vocab_file"),
            "field_config_file": resolved_bundle.get("field_config_file"),
            "sparse_runtime": sparse_runtime,
            "settings": settings,
            "e2e_config": asdict(cfg),
        },
        "phase0_full_config.json": {
            "stage": "phase0_sparse_full",
            "model_role": "PTT-Full",
            "hidden_dim": int(cfg.teacher_hidden_dim),
            "ptgd_spec_path": None,
            "sparse_runtime": sparse_runtime,
            "run_config": asdict(phase0_run_cfg),
        },
        "phase2_ptgd_config.json": {
            "stage": "phase2_ptgd_spec",
            "dataset_name": str(cfg.dataset_name),
            "topk_per_expert": int(cfg.topk_per_expert),
            "plusk_backbone_ancestors": bool(cfg.plusk_backbone_ancestors),
            "remove_root": bool(cfg.remove_root),
            "keep_sink": bool(cfg.keep_sink),
            "sink_name": str(cfg.sink_name),
            "enabled_layers": list(cfg.enabled_layers),
            "include_field_names": (
                list(cfg.include_field_names) if cfg.include_field_names is not None else None
            ),
            "drop_field_names": list(cfg.drop_field_names),
        },
        "phase3_distilled_config.json": {
            "stage": "phase3_sparse_distilled",
            "model_role": "PTT-Distilled",
            "hidden_dim": int(cfg.student_hidden_dim),
            "student_init_mode": str(cfg.phase3_student_init_mode),
            "enable_embedding_distill": bool(cfg.enable_embedding_distill_phase3),
            "phase3_stage_a_epochs": int(phase3_run_cfg.stage_a_epochs),
            "phase3_head_gate_warmup_epochs": int(
                phase3_run_cfg.stage_b_head_gate_warmup_epochs
            ),
            "phase3_kd_alpha": float(phase3_run_cfg.stage_b_kd_alpha),
            "phase3_kd_temperature": float(phase3_run_cfg.stage_b_kd_temperature),
            "sparse_runtime": sparse_runtime,
            "run_config": asdict(phase3_run_cfg),
        },
        "phase4_lite_config.json": {
            "stage": "phase4_sparse_lite_joint_kd",
            "model_role": "PTT-Lite",
            "lite_phase_mode": str(cfg.lite_phase_mode),
            "d_lite_candidates": list(cfg.lite_joint_d_lite_values),
            "selected_d_lite": int(cfg.fixed_lite_d_lite),
            "lambda_emb_candidates": list(cfg.lite_joint_lambda_emb_values),
            "selected_lambda_emb": float(cfg.fixed_lite_lambda_emb),
            "student_init_mode": str(cfg.lite_joint_student_init_mode),
            "l1_mode": str(cfg.lite_joint_l1_mode),
            "l1_epochs": int(cfg.lite_joint_l1_epochs),
            "l1_lr": float(cfg.lite_joint_l1_lr),
            "l2_epochs": int(cfg.lite_joint_l2_epochs),
            "l2_lr": float(cfg.lite_joint_l2_lr),
            "kd_alpha": float(cfg.lite_joint_kd_alpha),
            "kd_temperature": float(cfg.lite_joint_kd_temperature),
            "weight_decay": float(cfg.lite_joint_weight_decay),
            "dataset_backend": str(cfg.dataset_backend),
            "vocab_path_override": cfg.vocab_path_override,
            "include_field_names": (
                list(cfg.include_field_names) if cfg.include_field_names is not None else None
            ),
            "include_label_names": (
                list(cfg.include_label_names) if cfg.include_label_names is not None else None
            ),
            "drop_field_names": list(cfg.drop_field_names),
            "sparse_runtime": sparse_runtime,
        },
    }

    written: Dict[str, str] = {}
    fingerprints: Dict[str, str] = {}
    for filename, obj in payloads.items():
        target = snap_dir / filename
        encoded_text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
        target.write_text(encoded_text, encoding="utf-8")
        written[filename] = target.as_posix()
        fingerprints[filename] = hashlib.sha256(encoded_text.encode("utf-8")).hexdigest()

    manifest_file = snap_dir / "snapshots_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "files": written,
                "sha256": fingerprints,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    written["snapshots_manifest.json"] = manifest_file.as_posix()
    return written


def load_run_dir_settings(run_dir: Path | str) -> Optional[Dict[str, Any]]:
    """Load effective U1/E2E settings recorded in a run directory, if available."""
    root = Path(run_dir)
    master = root / "config_snapshots" / "u1_resolved_master.json"
    if master.is_file():
        obj = json.loads(master.read_text(encoding="utf-8"))
        if isinstance(obj.get("settings"), dict):
            return dict(obj["settings"])
        if isinstance(obj.get("e2e_config"), dict):
            return dict(obj["e2e_config"])
    run_cfg = root / "run_config.json"
    if run_cfg.is_file():
        obj = json.loads(run_cfg.read_text(encoding="utf-8"))
        if isinstance(obj.get("user_settings"), dict):
            return dict(obj["user_settings"])
        if isinstance(obj.get("config"), dict):
            return dict(obj["config"])
    summary = root / "summary_all.json"
    if summary.is_file():
        obj = json.loads(summary.read_text(encoding="utf-8"))
        if isinstance(obj.get("config"), dict):
            return dict(obj["config"])
    return None
