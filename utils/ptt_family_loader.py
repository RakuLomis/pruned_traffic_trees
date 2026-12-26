from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ngi_e2e_full_pipeline import E2EConfig, build_cfg as build_e2e_cfg
from ssl_distill_comparison import DEFAULT_DROP_FIELD_NAMES, estimate_hierarchical_moe_flops
from utils.dataset_quality import sha256_file
from utils.model_state import adapt_gat_state_keys
from utils.u1_config_resolver import (
    DEFAULT_U1_CONFIG_PATH,
    load_run_dir_settings,
    resolve_u1_settings,
)
from utils.unified_data_contract import resolve_effective_vocab_path


VALID_PTT_ROLES: Tuple[str, ...] = ("full", "distilled", "lite")


def _first_existing(paths: Sequence[Path]) -> Optional[Path]:
    for path in paths:
        if path is not None and path.is_file():
            return path
    return None


def _lambda_tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


def infer_checkpoint_metadata(ckpt_path: Path | str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load checkpoint on CPU and infer exact hidden_dim and num_classes from state_dict."""
    path = Path(ckpt_path)
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        raw_state = obj["model_state_dict"]
        wrapper = obj
    elif isinstance(obj, dict) and "lite_state_dict" in obj:
        raw_state = obj["lite_state_dict"]
        wrapper = obj
    elif isinstance(obj, dict):
        raw_state = obj
        wrapper = {}
    else:
        raise ValueError(f"Unsupported checkpoint object type in {path}: {type(obj)}")

    inferred_hidden_dim: Optional[int] = None
    if isinstance(wrapper.get("d_lite"), int):
        inferred_hidden_dim = int(wrapper["d_lite"])
    elif isinstance(wrapper.get("hidden_dim"), int):
        inferred_hidden_dim = int(wrapper["hidden_dim"])
    if "aggregator.0.weight" in raw_state and torch.is_tensor(raw_state["aggregator.0.weight"]):
        inferred_hidden_dim = int(raw_state["aggregator.0.weight"].shape[0])
    elif "flow_readout_head.repr_ln.weight" in raw_state and torch.is_tensor(raw_state["flow_readout_head.repr_ln.weight"]):
        inferred_hidden_dim = int(raw_state["flow_readout_head.repr_ln.weight"].shape[0])

    inferred_num_classes: Optional[int] = None
    if isinstance(wrapper.get("num_classes"), int):
        inferred_num_classes = int(wrapper["num_classes"])
    if "aggregator.4.weight" in raw_state and torch.is_tensor(raw_state["aggregator.4.weight"]):
        inferred_num_classes = int(raw_state["aggregator.4.weight"].shape[0])
    elif "flow_readout_head.flow_fc2.weight" in raw_state and torch.is_tensor(raw_state["flow_readout_head.flow_fc2.weight"]):
        inferred_num_classes = int(raw_state["flow_readout_head.flow_fc2.weight"].shape[0])

    inferred_flow_readout_mode = (
        "direction_5view_v2"
        if any(k.startswith("flow_readout_head.") for k in raw_state)
        else "legacy_mean_logits"
    )
    inferred_numerical_mode = (
        "presence_norm_v2"
        if any(".missing_token" in k for k in raw_state)
        else "legacy_bn"
    )
    inferred_ssl_mask_semantics = (
        "explicit_token"
        if any(k.endswith(".ssl_mask_token") for k in raw_state)
        else "zero_legacy"
    )

    expert_names = sorted(
        {
            key.split(".")[1]
            for key in raw_state.keys()
            if key.startswith("experts.") and len(key.split(".")) >= 3
        }
    )

    meta = {
        "checkpoint_path": path.as_posix(),
        "checkpoint_sha256": sha256_file(path),
        "inferred_hidden_dim": inferred_hidden_dim,
        "inferred_num_classes": inferred_num_classes,
        "inferred_flow_readout_mode": inferred_flow_readout_mode,
        "inferred_numerical_mode": inferred_numerical_mode,
        "inferred_ssl_mask_semantics": inferred_ssl_mask_semantics,
        "expert_names": expert_names,
        "stage": wrapper.get("stage") or wrapper.get("checkpoint_kind"),
        "lite_variant_name": wrapper.get("lite_variant_name"),
    }
    return raw_state, meta


def resolve_ptt_family_artifacts(
    run_dir: Path | str,
    *,
    dataset_name: Optional[str] = None,
    full_ckpt_path: Optional[Path | str] = None,
    distilled_ckpt_path: Optional[Path | str] = None,
    lite_ckpt_path: Optional[Path | str] = None,
    ptgd_spec_path: Optional[Path | str] = None,
    d_lite: int = 20,
    lambda_emb: float = 0.0,
) -> Dict[str, Optional[Path]]:
    """Locate PTT-Full, PTG-D, PTT-Distilled, and PTT-Lite artifacts under a run directory."""
    root = Path(run_dir)
    summary_artifacts: Dict[str, Any] = {}
    summary_file = root / "summary_all.json"
    if summary_file.is_file():
        try:
            summary_obj = json.loads(summary_file.read_text(encoding="utf-8"))
            summary_artifacts = dict(summary_obj.get("artifacts") or {})
        except Exception:
            summary_artifacts = {}

    comp_lite_ckpt: Optional[Path] = None
    comp_file = root / "comparison_summary.json"
    if comp_file.is_file():
        try:
            comp_obj = json.loads(comp_file.read_text(encoding="utf-8"))
            sel = (comp_obj.get("lite") or {}).get("selected_ckpt_path")
            if sel:
                cand = Path(str(sel))
                if cand.is_file():
                    comp_lite_ckpt = cand
        except Exception:
            comp_lite_ckpt = None

    # 1) PTT-Full checkpoint
    if full_ckpt_path:
        full_ckpt = Path(full_ckpt_path)
    else:
        candidates_full: List[Path] = []
        for key in ("phase0_sparse_full_ckpt", "phase0_full_ckpt"):
            if summary_artifacts.get(key):
                candidates_full.append(Path(str(summary_artifacts[key])))
        candidates_full.extend(
            [
                root / "phase0_sparse_full" / "phase0_sparse_full" / "best_stage_b_val_f1.pth",
                root / "phase0_sparse_full" / "best_stage_b_val_f1.pth",
                root / "phase0_full" / "phase0_full" / "best_stage_b_val_f1.pth",
                root / "phase0_full" / "best_stage_b_val_f1.pth",
            ]
        )
        full_ckpt = _first_existing(candidates_full)
        if full_ckpt is None:
            for sub in ("phase0_sparse_full", "phase0_full"):
                if (root / sub).is_dir():
                    matches = sorted((root / sub).glob("**/best_stage_b_val_f1.pth"))
                    if matches:
                        full_ckpt = matches[-1]
                        break

    # 2) PTG-D specification JSON
    if ptgd_spec_path:
        spec = Path(ptgd_spec_path)
    else:
        candidates_spec: List[Path] = []
        if summary_artifacts.get("phase2_ptgd_spec"):
            candidates_spec.append(Path(str(summary_artifacts["phase2_ptgd_spec"])))
        if dataset_name:
            candidates_spec.append(
                root / "phase2_ptgd_spec" / f"{dataset_name}_ptgd_topk5_plusk_noroot_sink.json"
            )
        spec = _first_existing(candidates_spec)
        if spec is None and (root / "phase2_ptgd_spec").is_dir():
            matches = sorted((root / "phase2_ptgd_spec").glob("*ptgd*.json"))
            spec = matches[-1] if matches else None

    # 3) PTT-Distilled checkpoint
    if distilled_ckpt_path:
        dist_ckpt = Path(distilled_ckpt_path)
    else:
        candidates_dist: List[Path] = []
        for key in ("phase3_sparse_distilled_ckpt", "phase3_distilled_ckpt"):
            if summary_artifacts.get(key):
                candidates_dist.append(Path(str(summary_artifacts[key])))
        candidates_dist.extend(
            [
                root / "phase3_sparse_distilled" / "phase3_sparse_distilled" / "best_stage_b_val_f1.pth",
                root / "phase3_sparse_distilled" / "best_stage_b_val_f1.pth",
                root / "phase3_distilled" / "phase3_distilled" / "best_stage_b_val_f1.pth",
                root / "phase3_distilled" / "best_stage_b_val_f1.pth",
                root / "phase5_sparse_v1_grouped_finetune" / "best_sparse_v1_val_f1.pth",
                root / "phase5_sparse_v0_finetune" / "best_sparse_v0_val_f1.pth",
            ]
        )
        dist_ckpt = _first_existing(candidates_dist)
        if dist_ckpt is None:
            for sub in ("phase3_sparse_distilled", "phase3_distilled"):
                if (root / sub).is_dir():
                    matches = sorted((root / sub).glob("**/best_stage_b_val_f1.pth"))
                    if matches:
                        dist_ckpt = matches[-1]
                        break

    # 4) PTT-Lite deploy checkpoint
    if lite_ckpt_path:
        lite_ckpt = Path(lite_ckpt_path)
    else:
        emb_tag = _lambda_tag(lambda_emb)
        candidates_lite: List[Path] = []
        if comp_lite_ckpt is not None:
            candidates_lite.append(comp_lite_ckpt)
        for sub in ("phase4_sparse_lite_joint_kd", "phase4_lite_joint_kd"):
            candidates_lite.append(
                root / sub / f"lite_joint_kd_d{int(d_lite)}_emb{emb_tag}_deploy.pth"
            )
            candidates_lite.append(
                root / sub / f"lite_joint_kd_d{int(d_lite)}_emb0p0_deploy.pth"
            )
            candidates_lite.append(
                root / sub / f"lite_joint_kd_d{int(d_lite)}_emb0p05_deploy.pth"
            )
        lite_ckpt = _first_existing(candidates_lite)
        if lite_ckpt is None:
            for sub in ("phase4_sparse_lite_joint_kd", "phase4_lite_joint_kd"):
                if (root / sub).is_dir():
                    matches = sorted((root / sub).glob(f"lite_joint_kd_d{int(d_lite)}*_deploy.pth"))
                    if not matches:
                        matches = sorted((root / sub).glob("*_deploy.pth"))
                    if matches:
                        lite_ckpt = matches[-1]
                        break

    return {
        "run_dir": root,
        "full_ckpt": full_ckpt,
        "ptgd_spec": spec,
        "distilled_ckpt": dist_ckpt,
        "lite_ckpt": lite_ckpt,
    }


def resolve_inference_e2e_config(
    *,
    run_dir: Optional[Path | str] = None,
    u1_config_path: Optional[Path | str] = DEFAULT_U1_CONFIG_PATH,
    use_u1_config: bool = True,
    dataset_name: Optional[str] = None,
    data_root: Optional[Path | str] = None,
    view_dir: Optional[Path | str] = None,
    ready_cache_root: Optional[Path | str] = None,
    ready_cache_path: Optional[Path | str] = None,
    dataset_backend: Optional[str] = None,
    require_audit: Optional[bool] = None,
    fallback_settings: Optional[Mapping[str, Any]] = None,
    num_workers: int = 0,
) -> Tuple[E2EConfig, Dict[str, Any]]:
    """Build a locked inference E2EConfig ensuring identical inputs across Full/Distilled/Lite."""
    merged: Dict[str, Any] = dict(fallback_settings or {})

    run_settings = load_run_dir_settings(run_dir) if run_dir is not None else None
    if run_settings is not None:
        merged.update(run_settings)
    elif use_u1_config and u1_config_path is not None and Path(u1_config_path).is_file():
        allow_missing = (require_audit is False)
        resolved = resolve_u1_settings(
            u1_config_path=u1_config_path,
            dataset_name=dataset_name or merged.get("dataset_name"),
            data_root_override=data_root,
            view_dir_override=view_dir,
            ready_cache_root_override=ready_cache_root,
            ready_cache_path_override=ready_cache_path,
            dataset_backend_override=dataset_backend,
            require_audit_override=require_audit,
            allow_missing_view_manifest=allow_missing,
        )
        merged.update(resolved["settings"])

    if dataset_name is not None:
        merged["dataset_name"] = str(dataset_name)
    if data_root is not None:
        merged["root_path"] = Path(data_root).as_posix()
    if ready_cache_root is not None:
        merged["model_ready_cache_root"] = Path(ready_cache_root).as_posix()
    if ready_cache_path is not None:
        merged["model_ready_cache_path"] = Path(ready_cache_path).as_posix()
    if dataset_backend is not None:
        merged["dataset_backend"] = str(dataset_backend)
    if require_audit is not None:
        merged["require_data_quality_audit"] = bool(require_audit)
    if not merged.get("drop_field_names"):
        merged["drop_field_names"] = list(DEFAULT_DROP_FIELD_NAMES)

    # Lock evaluation batching strictly to macro-batch N_B=32, P=32 without training accumulation splits.
    merged["enable_flow_centric_batching"] = True
    merged["enable_dynamic_flow_working_set"] = False
    merged["flow_micro_packets_per_flow"] = int(merged.get("flow_micro_packets_per_flow", 32))
    merged["flow_macro_flows_per_batch"] = int(merged.get("flow_macro_flows_per_batch", 32))
    merged["num_workers"] = int(num_workers)
    merged["model_ready_num_workers"] = int(num_workers)
    merged["persistent_workers"] = False

    e2e_cfg = build_e2e_cfg(merged)
    return e2e_cfg, merged


def load_ptt_family_sparse_model(
    *,
    e2e_cfg: E2EConfig,
    dataset_obj: Any,
    num_classes: int,
    ckpt_path: Path | str,
    device: torch.device,
    fallback_hidden_dim: int,
    sparse_mask_mode: str = "presence_mask",
    sparse_dispatch_mode: str = "grouped",
    renormalize_sparse_weights: bool = False,
    always_keep_experts: Sequence[str] = ("ip", "tcp_core"),
    collect_runtime_stats: bool = True,
) -> Tuple[SparseHierarchicalMoE, Dict[str, Any]]:
    """Instantiate SparseHierarchicalMoE with checkpoint-verified hidden_dim & D2 vocab."""
    raw_state, ckpt_meta = infer_checkpoint_metadata(ckpt_path)
    hidden_dim = int(ckpt_meta["inferred_hidden_dim"] or fallback_hidden_dim)
    ckpt_num_classes = ckpt_meta.get("inferred_num_classes")
    if ckpt_num_classes is not None and int(ckpt_num_classes) != int(num_classes):
        raise ValueError(
            f"Checkpoint num_classes={ckpt_num_classes} ({ckpt_path}) does not match "
            f"dataset num_classes={num_classes}. Check D2 view manifest / include_label_names."
        )

    vocab_path = str(resolve_effective_vocab_path(e2e_cfg))
    eff_ssl_mask = str(ckpt_meta.get("inferred_ssl_mask_semantics") or e2e_cfg.ssl_mask_semantics)
    eff_num_mode = str(ckpt_meta.get("inferred_numerical_mode") or getattr(e2e_cfg, "numerical_mode", "legacy_bn"))
    eff_readout_mode = str(ckpt_meta.get("inferred_flow_readout_mode") or getattr(e2e_cfg, "flow_readout_mode", "legacy_mean_logits"))
    model = SparseHierarchicalMoE(
        config_path=str(e2e_cfg.config_path),
        vocab_path=vocab_path,
        num_classes=int(num_classes),
        expert_graph_info=dataset_obj.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=hidden_dim,
        num_heads=int(e2e_cfg.num_heads),
        dropout_rate=float(e2e_cfg.dropout_rate),
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=eff_ssl_mask,
        numerical_mode=eff_num_mode,
        ngi_salience_mode=str(getattr(e2e_cfg, "ngi_salience_mode", "legacy_all_sigmoid")),
        ngi_temperature=float(getattr(e2e_cfg, "ngi_temperature", 0.2)),
        flow_readout_mode=eff_readout_mode,
        max_packets_per_flow=int(getattr(e2e_cfg, "flow_micro_packets_per_flow", 32)),
        prune_unused_field_embedders=bool(getattr(e2e_cfg, "prune_unused_field_embedders", False)),
        sparse_mask_mode=str(sparse_mask_mode),
        sparse_dispatch_mode=str(sparse_dispatch_mode),
        renormalize_sparse_weights=bool(renormalize_sparse_weights),
        always_keep_experts=[str(x) for x in always_keep_experts],
        collect_runtime_stats=bool(collect_runtime_stats),
    ).to(device)

    adapted_state = adapt_gat_state_keys(raw_state, model.state_dict())
    missing, unexpected = model.load_state_dict(adapted_state, strict=False)
    critical_missing = [
        k for k in missing if not (k.startswith("flow_") and not k.startswith("flow_readout_head."))
    ]
    if critical_missing:
        raise RuntimeError(
            f"Missing model parameters when loading {ckpt_path} (hidden_dim={hidden_dim}): "
            f"{critical_missing[:10]}"
        )
    model.eval()
    ckpt_meta["effective_hidden_dim"] = hidden_dim
    ckpt_meta["effective_num_classes"] = int(num_classes)
    ckpt_meta["unexpected_keys_ignored"] = list(unexpected)
    return model, ckpt_meta


def compute_exact_sparse_flops(
    *,
    expert_graphs: Dict[str, Dict[str, Any]],
    hidden_dim: int,
    num_heads: int,
    packets_per_batch: int,
    metrics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """Compute both dense-equivalent and per-expert weighted effective sparse FLOPs."""
    flops_rep = estimate_hierarchical_moe_flops(
        expert_graphs=expert_graphs,
        hidden_dim=int(hidden_dim),
        num_heads=int(num_heads),
        packets_per_batch=int(packets_per_batch),
        train_multiplier=3.0,
    )
    dense_flops = float(flops_rep["forward_flops_per_batch"])
    sparse_stats = ((metrics or {}).get("sparse_stats") or {}) if metrics else {}
    ratios_by_expert = dict(sparse_stats.get("active_sample_ratio_by_expert") or {})
    expert_details = dict(flops_rep.get("experts") or {})

    if ratios_by_expert and expert_details:
        effective = 0.0
        for name, detail in expert_details.items():
            per_pkt = float(detail.get("forward_flops_per_packet", 0.0))
            ratio = float(ratios_by_expert.get(name, 1.0))
            effective += per_pkt * float(packets_per_batch) * ratio
    elif ratios_by_expert:
        mean_ratio = sum(float(v) for v in ratios_by_expert.values()) / max(1, len(ratios_by_expert))
        effective = dense_flops * mean_ratio
    elif "mean_presence_skip_ratio" in sparse_stats:
        effective = dense_flops * (1.0 - float(sparse_stats.get("mean_presence_skip_ratio", 0.0)))
    else:
        effective = dense_flops

    return {
        "dense_equivalent_flops_per_batch": dense_flops,
        "effective_sparse_flops_per_batch": effective,
        "total_nodes": int(flops_rep.get("total_nodes", 0)),
        "total_edges": int(flops_rep.get("total_edges", 0)),
    }
