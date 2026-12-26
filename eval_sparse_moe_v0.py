from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import torch
import torch.nn.functional as F

from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ngi_e2e_full_pipeline import (
    E2EConfig,
    build_distilled_dataloaders,
    load_distilled_teacher_model,
    safe_div,
    to_jsonable,
)
from ssl_distill_comparison import (
    DEFAULT_DROP_FIELD_NAMES,
    estimate_hierarchical_moe_flops,
    maybe_drop_fields_from_batch,
    move_batch_to_device,
    set_seed,
)
from utils.flow_batch_components import aggregate_logits_by_flow_tensor
from utils.metrics import calculate_metrics
from utils.model_state import adapt_gat_state_keys
from utils.ptt_family_loader import (
    VALID_PTT_ROLES,
    compute_exact_sparse_flops,
    load_ptt_family_sparse_model,
    resolve_inference_e2e_config,
    resolve_ptt_family_artifacts,
)
from utils.u1_config_resolver import DEFAULT_U1_CONFIG_PATH
from utils.unified_data_contract import resolve_effective_vocab_path


# ==============================
# Global Editable Shortcuts (U1 Defaults)
# Edit paths in `configs/unified_cross_dataset_u1_config.yaml` (`paths:` block)
# ==============================
GLOBAL_U1_CONFIG_PATH = str(DEFAULT_U1_CONFIG_PATH.as_posix())
GLOBAL_DATASET_NAME = "cstnet_tls_1.3_tls_core_v2"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_RUN_DIR = "./outputs/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline"
GLOBAL_FULL_CKPT_PATH = None
GLOBAL_DISTILLED_CKPT_PATH = None
GLOBAL_SPARSE_CKPT_PATH = None
GLOBAL_LITE_CKPT_PATH = None
GLOBAL_PTGD_SPEC_PATH = None


@dataclass
class SparseV0Config:
    dataset_name: str = GLOBAL_DATASET_NAME
    root_path: str = GLOBAL_ROOT_PATH
    config_path: str = GLOBAL_CONFIG_PATH
    vocab_path_override: Optional[str] = None
    include_field_names: Optional[tuple[str, ...]] = None
    include_label_names: Optional[tuple[str, ...]] = None
    dataset_backend: str = "npz"
    model_ready_cache_path: Optional[str] = None
    model_ready_cache_root: Optional[str] = "./data/processed/model_ready_cache"
    model_ready_cache_policy: str = "require"
    packet_selection_policy: str = "first_n"
    data_quality_audit_path: Optional[str] = None
    require_data_quality_audit: bool = True
    ssl_mask_semantics: str = "zero_legacy"
    counter_mode: str = "legacy_raw"
    numerical_mode: str = "legacy_bn"
    ptg_root_mode: str = "legacy_root"
    sink_in_readout: bool = True
    enforce_physical_only_batch: bool = False
    ngi_salience_mode: str = "legacy_all_sigmoid"
    ngi_temperature: float = 0.2
    flow_readout_mode: str = "legacy_mean_logits"
    prune_unused_field_embedders: bool = False

    run_dir: str = GLOBAL_RUN_DIR
    full_ckpt_path: Optional[str] = GLOBAL_FULL_CKPT_PATH
    distilled_ckpt_path: Optional[str] = GLOBAL_DISTILLED_CKPT_PATH
    sparse_ckpt_path: Optional[str] = GLOBAL_SPARSE_CKPT_PATH
    lite_ckpt_path: Optional[str] = GLOBAL_LITE_CKPT_PATH
    ptgd_spec_path: Optional[str] = GLOBAL_PTGD_SPEC_PATH
    output_subdir: str = "ptt_family_eval"

    enabled_layers: tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    drop_field_names: tuple[str, ...] = (*DEFAULT_DROP_FIELD_NAMES, "ip.id")
    sink_name: str = "__VIRTUAL_SINK__"

    teacher_hidden_dim: int = 128
    student_hidden_dim: int = 32
    lite_d_lite: int = 20
    lite_lambda_emb: float = 0.0
    num_heads: int = 4
    dropout_rate: float = 0.1
    batch_size: int = 1024
    num_workers: int = 0
    persistent_workers: bool = False
    prefetch_factor: int = 2
    seed: int = 42

    enable_flow_centric_batching: bool = True
    flow_micro_packets_per_flow: int = 32
    flow_macro_flows_per_batch: int = 32

    sparse_mask_mode: str = "presence_mask"
    sparse_dispatch_mode: str = "grouped"
    renormalize_sparse_weights: bool = False
    always_keep_experts: tuple[str, ...] = ("ip", "tcp_core")
    sparse_mask_modes: tuple[str, ...] = ("batch_skip_only", "presence_mask")
    sparse_dispatch_modes: tuple[str, ...] = ("batch", "grouped")


def _first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def resolve_artifacts(cfg: SparseV0Config) -> tuple[Path, Path, Path, Path]:
    """Legacy single-model artifact resolver kept for backward compatibility."""
    resolved = resolve_ptt_family_artifacts(
        cfg.run_dir,
        dataset_name=cfg.dataset_name,
        distilled_ckpt_path=cfg.distilled_ckpt_path,
        ptgd_spec_path=cfg.ptgd_spec_path,
        d_lite=cfg.lite_d_lite,
        lambda_emb=cfg.lite_lambda_emb,
    )
    run_dir = Path(cfg.run_dir)
    ckpt = resolved["distilled_ckpt"]
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError(f"Cannot locate distilled checkpoint under: {run_dir}")
    spec = resolved["ptgd_spec"]
    if spec is None or not spec.exists():
        raise FileNotFoundError(f"Cannot locate PTG-d spec under: {run_dir}")

    sparse_ckpt = (
        Path(cfg.sparse_ckpt_path)
        if cfg.sparse_ckpt_path
        else _first_existing(
            [
                run_dir / "phase5_sparse_v1_grouped_finetune" / "best_sparse_v1_val_f1.pth",
                run_dir / "phase5_sparse_v1_grouped_finetune" / "sparse_v1_grouped_finetuned_final.pth",
                run_dir / "phase5_sparse_v0_finetune" / "best_sparse_v0_val_f1.pth",
                run_dir / "phase5_sparse_v0_finetune" / "sparse_v0_finetuned_final.pth",
            ]
        )
    )
    if sparse_ckpt is None:
        sparse_ckpt = ckpt
    if not sparse_ckpt.exists():
        raise FileNotFoundError(f"Cannot locate sparse checkpoint: {sparse_ckpt}")
    return run_dir, ckpt, sparse_ckpt, spec


def make_e2e_cfg(cfg: SparseV0Config) -> E2EConfig:
    return E2EConfig(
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
        data_quality_audit_path=cfg.data_quality_audit_path,
        require_data_quality_audit=cfg.require_data_quality_audit,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        counter_mode=cfg.counter_mode,
        numerical_mode=cfg.numerical_mode,
        ptg_root_mode=cfg.ptg_root_mode,
        sink_in_readout=cfg.sink_in_readout,
        enforce_physical_only_batch=cfg.enforce_physical_only_batch,
        ngi_salience_mode=cfg.ngi_salience_mode,
        ngi_temperature=cfg.ngi_temperature,
        flow_readout_mode=cfg.flow_readout_mode,
        prune_unused_field_embedders=cfg.prune_unused_field_embedders,
        enabled_layers=cfg.enabled_layers,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
        drop_field_names=cfg.drop_field_names,
        sink_name=cfg.sink_name,
        teacher_hidden_dim=int(cfg.teacher_hidden_dim),
        student_hidden_dim=int(cfg.student_hidden_dim),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        persistent_workers=bool(cfg.persistent_workers),
        prefetch_factor=int(cfg.prefetch_factor),
        seed=int(cfg.seed),
        enable_flow_centric_batching=bool(cfg.enable_flow_centric_batching),
        enable_dynamic_flow_working_set=False,
        flow_micro_packets_per_flow=int(cfg.flow_micro_packets_per_flow),
        flow_macro_flows_per_batch=int(cfg.flow_macro_flows_per_batch),
    )


def load_sparse_model(
    cfg: SparseV0Config,
    train_ds,
    num_classes: int,
    device: torch.device,
    ckpt_path: Path,
    sparse_mask_mode: str,
    sparse_dispatch_mode: str = "batch",
    hidden_dim: Optional[int] = None,
) -> SparseHierarchicalMoE:
    e2e_cfg = make_e2e_cfg(cfg)
    vocab_path = str(resolve_effective_vocab_path(e2e_cfg))
    eff_dim = int(hidden_dim if hidden_dim is not None else cfg.student_hidden_dim)
    model = SparseHierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=eff_dim,
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=str(cfg.ssl_mask_semantics),
        sparse_mask_mode=str(sparse_mask_mode),
        sparse_dispatch_mode=str(sparse_dispatch_mode),
        renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
        always_keep_experts=list(cfg.always_keep_experts),
        collect_runtime_stats=True,
    ).to(device)
    obj = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    state = adapt_gat_state_keys(state, model.state_dict())
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def evaluate_sparse(
    model: SparseHierarchicalMoE,
    loader,
    device: torch.device,
    num_classes: int,
    drop_fields: List[str],
) -> Dict[str, Any]:
    prev_collect = getattr(model, "collect_runtime_stats", None)
    if prev_collect is not None:
        model.collect_runtime_stats = True
    try:
        model.eval()
        cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
        total_loss = 0.0
        total_items = 0
        stats_rows: List[Dict[str, Any]] = []
        for batch in loader:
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
            stats = model.get_sparse_stats() if hasattr(model, "get_sparse_stats") else {}
            if stats:
                stats_rows.append(stats)

        metrics = calculate_metrics(cm)
        metrics["loss"] = total_loss / max(1, total_items)
        if stats_rows:
            ratio_sums: Dict[str, float] = {}
            ratio_counts: Dict[str, int] = {}
            for row in stats_rows:
                for name, value in (row.get("active_sample_ratio_by_expert", {}) or {}).items():
                    ratio_sums[name] = ratio_sums.get(name, 0.0) + float(value)
                    ratio_counts[name] = ratio_counts.get(name, 0) + 1
            active_ratio_by_expert = {
                name: ratio_sums[name] / max(1, ratio_counts[name])
                for name in sorted(ratio_sums)
            }
            metrics["sparse_stats"] = {
                "mean_executed_experts": sum(float(x.get("num_experts_executed", 0.0)) for x in stats_rows) / len(stats_rows),
                "mean_skipped_experts": sum(float(x.get("num_experts_skipped", 0.0)) for x in stats_rows) / len(stats_rows),
                "mean_batch_active_experts": sum(float(x.get("batch_active_experts_mean", 0.0)) for x in stats_rows) / len(stats_rows),
                "mean_presence_skip_ratio": sum(float(x.get("presence_skip_ratio", 0.0)) for x in stats_rows) / len(stats_rows),
                "active_sample_ratio_by_expert": active_ratio_by_expert,
                "num_batches": len(stats_rows),
            }
        else:
            metrics["sparse_stats"] = {}
        return metrics
    finally:
        if prev_collect is not None:
            model.collect_runtime_stats = bool(prev_collect)


def row_from_metrics(
    name: str,
    metrics: Dict[str, Any],
    params: int,
    flops: Optional[float],
    *,
    hidden_dim: Optional[int] = None,
    dense_equivalent_flops: Optional[float] = None,
) -> Dict[str, Any]:
    f1 = metrics.get("f1_macro")
    sparse_stats = metrics.get("sparse_stats", {}) or {}
    row: Dict[str, Any] = {
        "model": name,
        "hidden_dim": hidden_dim,
        "accuracy": metrics.get("accuracy"),
        "f1_macro": f1,
        "loss": metrics.get("loss"),
        "params_total": params,
        "forward_flops_per_batch": flops,
        "effective_sparse_flops_per_batch": flops,
        "dense_equivalent_flops_per_batch": dense_equivalent_flops if dense_equivalent_flops is not None else flops,
        "f1_per_million_params": safe_div(float(f1), params / 1_000_000.0) if f1 is not None else None,
        "f1_per_gflop": safe_div(float(f1), float(flops) / 1_000_000_000.0) if f1 is not None and flops else None,
        "mean_executed_experts": sparse_stats.get("mean_executed_experts"),
        "mean_skipped_experts": sparse_stats.get("mean_skipped_experts"),
        "mean_batch_active_experts": sparse_stats.get("mean_batch_active_experts"),
        "mean_presence_skip_ratio": sparse_stats.get("mean_presence_skip_ratio"),
        "active_sample_ratio_mean": (
            sum((sparse_stats.get("active_sample_ratio_by_expert", {}) or {}).values())
            / max(1, len((sparse_stats.get("active_sample_ratio_by_expert", {}) or {})))
            if sparse_stats.get("active_sample_ratio_by_expert")
            else None
        ),
    }
    return row


def estimate_sparse_grouped_flops(
    dense_flops: Optional[float],
    metrics: Dict[str, Any],
    flops_report: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    if dense_flops is None:
        return None
    ratios = (metrics.get("sparse_stats", {}) or {}).get("active_sample_ratio_by_expert", {}) or {}
    if flops_report and ratios and flops_report.get("experts"):
        packets_per_batch = float(flops_report.get("packets_per_batch_assumed", 1))
        return sum(
            float(detail.get("forward_flops_per_packet", 0.0))
            * packets_per_batch
            * float(ratios.get(name, 1.0))
            for name, detail in (flops_report.get("experts") or {}).items()
        )
    if not ratios:
        skip_ratio = float((metrics.get("sparse_stats", {}) or {}).get("mean_presence_skip_ratio", 0.0))
        return float(dense_flops) * (1.0 - skip_ratio)
    mean_active_ratio = sum(float(v) for v in ratios.values()) / max(1, len(ratios))
    return float(dense_flops) * mean_active_ratio


@torch.no_grad()
def compare_sparse_outputs(
    model_a: SparseHierarchicalMoE,
    model_b: SparseHierarchicalMoE,
    loader,
    device: torch.device,
    num_classes: int,
    drop_fields: List[str],
) -> Dict[str, Any]:
    model_a.eval()
    model_b.eval()
    max_abs = 0.0
    total_abs = 0.0
    total_values = 0
    agree = 0
    total_flows = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_fields)
        any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids", None)
        logits_a, _ = model_a(batch)
        logits_b, _ = model_b(batch)
        flow_a, _, _ = aggregate_logits_by_flow_tensor(logits_a, labels, flow_ids, num_classes, method="mean_logits")
        flow_b, _, _ = aggregate_logits_by_flow_tensor(logits_b, labels, flow_ids, num_classes, method="mean_logits")
        if flow_a.size(0) == 0 or flow_b.size(0) == 0:
            continue
        diff = (flow_a - flow_b).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        total_abs += float(diff.sum().item())
        total_values += int(diff.numel())
        pred_a = flow_a.argmax(dim=1)
        pred_b = flow_b.argmax(dim=1)
        agree += int((pred_a == pred_b).sum().item())
        total_flows += int(pred_a.numel())
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": total_abs / max(1, total_values),
        "top1_agreement": agree / max(1, total_flows),
        "flows": total_flows,
    }


def evaluate_ptt_family(
    *,
    run_dir: Path | str,
    e2e_cfg: E2EConfig,
    models_to_eval: Sequence[str] = VALID_PTT_ROLES,
    full_ckpt_path: Optional[Path | str] = None,
    distilled_ckpt_path: Optional[Path | str] = None,
    lite_ckpt_path: Optional[Path | str] = None,
    ptgd_spec_path: Optional[Path | str] = None,
    d_lite: Optional[int] = None,
    lambda_emb: Optional[float] = None,
    sparse_mask_mode: str = "presence_mask",
    sparse_dispatch_mode: str = "grouped",
    renormalize_sparse_weights: bool = False,
    always_keep_experts: Sequence[str] = ("ip", "tcp_core"),
    output_subdir: str = "ptt_family_eval",
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate PTT-Full, PTT-Distilled, and PTT-Lite under identical U1/D2 inference conditions."""
    eff_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(e2e_cfg.seed), deterministic=True)
    eff_d_lite = int(d_lite if d_lite is not None else e2e_cfg.fixed_lite_d_lite)
    eff_lambda_emb = float(lambda_emb if lambda_emb is not None else e2e_cfg.fixed_lite_lambda_emb)

    artifacts = resolve_ptt_family_artifacts(
        run_dir,
        dataset_name=e2e_cfg.dataset_name,
        full_ckpt_path=full_ckpt_path,
        distilled_ckpt_path=distilled_ckpt_path,
        lite_ckpt_path=lite_ckpt_path,
        ptgd_spec_path=ptgd_spec_path,
        d_lite=eff_d_lite,
        lambda_emb=eff_lambda_emb,
    )
    out_dir = Path(run_dir) / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    requested_roles = [r.strip().lower() for r in models_to_eval]
    unknown = [r for r in requested_roles if r not in VALID_PTT_ROLES]
    if unknown:
        raise ValueError(f"Unsupported model roles {unknown}; expected subset of {VALID_PTT_ROLES}")

    packets_per_batch = int(e2e_cfg.flow_micro_packets_per_flow * e2e_cfg.flow_macro_flows_per_batch)
    drop_fields = list(e2e_cfg.drop_field_names)
    rows: List[Dict[str, Any]] = []
    model_reports: Dict[str, Any] = {}

    # 1) PTT-Full (Full PTG, d_F=128)
    if "full" in requested_roles and artifacts["full_ckpt"] is not None and artifacts["full_ckpt"].is_file():
        full_ds, _, _, full_test_loader, num_classes = build_distilled_dataloaders(
            e2e_cfg, None, eval_only=True
        )
        full_model, full_meta = load_ptt_family_sparse_model(
            e2e_cfg=e2e_cfg,
            dataset_obj=full_ds,
            num_classes=num_classes,
            ckpt_path=artifacts["full_ckpt"],
            device=eff_device,
            fallback_hidden_dim=int(e2e_cfg.teacher_hidden_dim),
            sparse_mask_mode=sparse_mask_mode,
            sparse_dispatch_mode=sparse_dispatch_mode,
            renormalize_sparse_weights=renormalize_sparse_weights,
            always_keep_experts=always_keep_experts,
            collect_runtime_stats=True,
        )
        full_metrics = evaluate_sparse(full_model, full_test_loader, eff_device, num_classes, drop_fields)
        full_flops = compute_exact_sparse_flops(
            expert_graphs=full_ds.expert_graphs,
            hidden_dim=int(full_meta["effective_hidden_dim"]),
            num_heads=int(e2e_cfg.num_heads),
            packets_per_batch=packets_per_batch,
            metrics=full_metrics,
        )
        full_params = int(sum(p.numel() for p in full_model.parameters()))
        rows.append(
            row_from_metrics(
                "PTT-Full",
                full_metrics,
                full_params,
                full_flops["effective_sparse_flops_per_batch"],
                hidden_dim=int(full_meta["effective_hidden_dim"]),
                dense_equivalent_flops=full_flops["dense_equivalent_flops_per_batch"],
            )
        )
        model_reports["PTT-Full"] = {
            "checkpoint": full_meta,
            "metrics": full_metrics,
            "flops": full_flops,
            "params_total": full_params,
        }
        del full_model, full_ds, full_test_loader
        gc.collect()

    # 2) PTT-Distilled (PTG-D, d_D=32) and 3) PTT-Lite (PTG-D, d_L=20) share the exact PTG-D test loader
    need_ptgd = any(
        role in requested_roles
        and artifacts.get(f"{role}_ckpt") is not None
        and artifacts[f"{role}_ckpt"].is_file()
        for role in ("distilled", "lite")
    )
    if need_ptgd:
        spec = artifacts["ptgd_spec"]
        if spec is None or not spec.is_file():
            raise FileNotFoundError(
                f"PTG-D specification JSON is required to evaluate Distilled/Lite models under {run_dir}"
            )
        ptgd_ds, _, _, ptgd_test_loader, num_classes = build_distilled_dataloaders(
            e2e_cfg, str(spec), eval_only=True
        )
        for role, display_name, fallback_dim in (
            ("distilled", "PTT-Distilled", int(e2e_cfg.student_hidden_dim)),
            ("lite", "PTT-Lite", eff_d_lite),
        ):
            ckpt_path = artifacts.get(f"{role}_ckpt")
            if role not in requested_roles or ckpt_path is None or not ckpt_path.is_file():
                continue
            model, ckpt_meta = load_ptt_family_sparse_model(
                e2e_cfg=e2e_cfg,
                dataset_obj=ptgd_ds,
                num_classes=num_classes,
                ckpt_path=ckpt_path,
                device=eff_device,
                fallback_hidden_dim=fallback_dim,
                sparse_mask_mode=sparse_mask_mode,
                sparse_dispatch_mode=sparse_dispatch_mode,
                renormalize_sparse_weights=renormalize_sparse_weights,
                always_keep_experts=always_keep_experts,
                collect_runtime_stats=True,
            )
            metrics = evaluate_sparse(model, ptgd_test_loader, eff_device, num_classes, drop_fields)
            flops = compute_exact_sparse_flops(
                expert_graphs=ptgd_ds.expert_graphs,
                hidden_dim=int(ckpt_meta["effective_hidden_dim"]),
                num_heads=int(e2e_cfg.num_heads),
                packets_per_batch=packets_per_batch,
                metrics=metrics,
            )
            params = int(sum(p.numel() for p in model.parameters()))
            rows.append(
                row_from_metrics(
                    display_name,
                    metrics,
                    params,
                    flops["effective_sparse_flops_per_batch"],
                    hidden_dim=int(ckpt_meta["effective_hidden_dim"]),
                    dense_equivalent_flops=flops["dense_equivalent_flops_per_batch"],
                )
            )
            model_reports[display_name] = {
                "checkpoint": ckpt_meta,
                "metrics": metrics,
                "flops": flops,
                "params_total": params,
            }
            del model
            gc.collect()
        del ptgd_ds, ptgd_test_loader
        gc.collect()

    if not rows:
        raise FileNotFoundError(
            f"No matching checkpoints found for requested models {requested_roles} under {run_dir}. "
            f"Resolved artifacts: { {k: (v.as_posix() if v else None) for k, v in artifacts.items()} }"
        )

    summary_csv = out_dir / "ptt_family_eval_summary.csv"
    report_json = out_dir / "ptt_family_eval_report.json"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": e2e_cfg.dataset_name,
        "dataset_backend": e2e_cfg.dataset_backend,
        "vocab_path": str(resolve_effective_vocab_path(e2e_cfg)),
        "drop_field_names": list(e2e_cfg.drop_field_names),
        "sparse_runtime": {
            "sparse_mask_mode": sparse_mask_mode,
            "sparse_dispatch_mode": sparse_dispatch_mode,
            "renormalize_sparse_weights": renormalize_sparse_weights,
            "always_keep_experts": list(always_keep_experts),
        },
        "artifacts": {k: (v.as_posix() if v is not None else None) for k, v in artifacts.items()},
        "models": model_reports,
        "summary_rows": rows,
        "outputs": {
            "summary_csv": summary_csv.as_posix(),
            "report_json": report_json.as_posix(),
        },
    }
    report_json.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PTT Eval] Wrote summary: {summary_csv}")
    print(f"[PTT Eval] Wrote report:  {report_json}")
    return report


def run_legacy_sparse_v0_mode_comparison(cfg: SparseV0Config, e2e_cfg: E2EConfig) -> Dict[str, Any]:
    """Optional sparse dispatch mode consistency comparison (batch vs grouped) on PTT-Distilled."""
    set_seed(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir, ckpt_path, sparse_ckpt_path, spec_path = resolve_artifacts(cfg)
    out_dir = run_dir / "phase5_sparse_v0"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(
        e2e_cfg, str(spec_path), eval_only=True
    )
    dense_model = load_distilled_teacher_model(e2e_cfg, train_ds, num_classes, device, ckpt_path)
    sparse_models = {}
    for mask_mode in cfg.sparse_mask_modes:
        for dispatch_mode in cfg.sparse_dispatch_modes:
            if mask_mode == "batch_skip_only" and dispatch_mode == "grouped":
                continue
            name = f"{mask_mode}_{dispatch_mode}"
            sparse_models[name] = load_sparse_model(
                cfg,
                train_ds,
                num_classes,
                device,
                sparse_ckpt_path,
                sparse_mask_mode=mask_mode,
                sparse_dispatch_mode=dispatch_mode,
                hidden_dim=int(e2e_cfg.student_hidden_dim),
            )

    from ngi_e2e_full_pipeline import evaluate_lite_joint

    drop_fields = list(e2e_cfg.drop_field_names)
    dense_metrics = evaluate_lite_joint(dense_model, test_loader, device, num_classes, drop_fields)
    sparse_metrics_by_mode = {
        name: evaluate_sparse(model, test_loader, device, num_classes, drop_fields)
        for name, model in sparse_models.items()
    }
    consistency = {}
    if "presence_mask_batch" in sparse_models and "presence_mask_grouped" in sparse_models:
        consistency["presence_batch_vs_grouped"] = compare_sparse_outputs(
            sparse_models["presence_mask_batch"],
            sparse_models["presence_mask_grouped"],
            test_loader,
            device,
            num_classes,
            drop_fields,
        )

    packets_per_batch = int(e2e_cfg.flow_micro_packets_per_flow * e2e_cfg.flow_macro_flows_per_batch)
    flops_rep = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=int(e2e_cfg.student_hidden_dim),
        num_heads=int(e2e_cfg.num_heads),
        packets_per_batch=packets_per_batch,
        train_multiplier=3.0,
    )
    dense_flops = flops_rep.get("forward_flops_per_batch")
    sparse_flops_by_mode = {}
    for mode, metrics in sparse_metrics_by_mode.items():
        if mode.endswith("_grouped"):
            sparse_flops_by_mode[mode] = estimate_sparse_grouped_flops(dense_flops, metrics, flops_rep)
        else:
            skip_ratio = float(metrics.get("sparse_stats", {}).get("mean_presence_skip_ratio", 0.0))
            sparse_flops_by_mode[mode] = float(dense_flops) * (1.0 - skip_ratio) if dense_flops is not None else None

    dense_params = int(sum(p.numel() for p in dense_model.parameters()))
    rows = [
        row_from_metrics(
            "dense_distilled",
            dense_metrics,
            dense_params,
            dense_flops,
            hidden_dim=int(e2e_cfg.student_hidden_dim),
            dense_equivalent_flops=dense_flops,
        )
    ]
    for mode, model in sparse_models.items():
        sparse_params = int(sum(p.numel() for p in model.parameters()))
        rows.append(
            row_from_metrics(
                f"sparse_v0_{mode}",
                sparse_metrics_by_mode[mode],
                sparse_params,
                sparse_flops_by_mode[mode],
                hidden_dim=int(e2e_cfg.student_hidden_dim),
                dense_equivalent_flops=dense_flops,
            )
        )
    pd.DataFrame(rows).to_csv(out_dir / "sparse_v0_summary.csv", index=False)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "dense_metrics": dense_metrics,
        "sparse_metrics_by_mode": sparse_metrics_by_mode,
        "consistency": consistency,
        "flops_report": flops_rep,
        "summary_rows": rows,
    }
    (out_dir / "sparse_v0_report.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified evaluation for PTT-Full, PTT-Distilled, and PTT-Lite."
    )
    parser.add_argument("--u1-config", type=Path, default=Path(GLOBAL_U1_CONFIG_PATH))
    parser.add_argument("--use-internal-settings", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=Path(GLOBAL_RUN_DIR))
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--view-dir", type=Path, default=None)
    parser.add_argument("--ready-cache-root", type=Path, default=None)
    parser.add_argument("--ready-cache-path", type=Path, default=None)
    parser.add_argument("--dataset-backend", choices=["npz", "csv", "auto"], default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(VALID_PTT_ROLES),
        choices=list(VALID_PTT_ROLES),
        help="Subset of PTT models to evaluate (default: full distilled lite).",
    )
    parser.add_argument("--full-ckpt", type=Path, default=None)
    parser.add_argument("--distilled-ckpt", type=Path, default=None)
    parser.add_argument("--lite-ckpt", type=Path, default=None)
    parser.add_argument("--ptgd-spec", type=Path, default=None)
    parser.add_argument("--d-lite", type=int, default=None)
    parser.add_argument("--lambda-emb", type=float, default=None)
    parser.add_argument("--output-subdir", type=str, default="ptt_family_eval")
    parser.add_argument("--no-require-audit", action="store_true")
    parser.add_argument(
        "--legacy-v0-modes",
        action="store_true",
        help="Also run batch-vs-grouped sparse execution consistency check on PTT-Distilled.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    base_cfg = SparseV0Config(run_dir=args.run_dir.as_posix())
    e2e_cfg, merged_settings = resolve_inference_e2e_config(
        run_dir=args.run_dir,
        u1_config_path=args.u1_config,
        use_u1_config=(not args.use_internal_settings),
        dataset_name=args.dataset,
        data_root=args.data_root,
        view_dir=args.view_dir,
        ready_cache_root=args.ready_cache_root,
        ready_cache_path=args.ready_cache_path,
        dataset_backend=args.dataset_backend,
        require_audit=(False if args.no_require_audit else None),
        fallback_settings=asdict(base_cfg),
        num_workers=0,
    )
    evaluate_ptt_family(
        run_dir=args.run_dir,
        e2e_cfg=e2e_cfg,
        models_to_eval=args.models,
        full_ckpt_path=args.full_ckpt,
        distilled_ckpt_path=args.distilled_ckpt,
        lite_ckpt_path=args.lite_ckpt,
        ptgd_spec_path=args.ptgd_spec,
        d_lite=args.d_lite,
        lambda_emb=args.lambda_emb,
        sparse_mask_mode=str(merged_settings.get("sparse_mask_mode", "presence_mask")),
        sparse_dispatch_mode=str(merged_settings.get("sparse_dispatch_mode", "grouped")),
        renormalize_sparse_weights=bool(merged_settings.get("sparse_renormalize_weights", False)),
        always_keep_experts=tuple(merged_settings.get("sparse_always_keep_experts", ("ip", "tcp_core"))),
        output_subdir=args.output_subdir,
    )
    if args.legacy_v0_modes:
        if args.distilled_ckpt is not None:
            base_cfg.distilled_ckpt_path = args.distilled_ckpt.as_posix()
        if args.ptgd_spec is not None:
            base_cfg.ptgd_spec_path = args.ptgd_spec.as_posix()
        base_cfg.dataset_name = e2e_cfg.dataset_name
        base_cfg.root_path = e2e_cfg.root_path
        base_cfg.config_path = e2e_cfg.config_path
        base_cfg.vocab_path_override = e2e_cfg.vocab_path_override
        base_cfg.include_field_names = e2e_cfg.include_field_names
        base_cfg.include_label_names = e2e_cfg.include_label_names
        base_cfg.dataset_backend = e2e_cfg.dataset_backend
        base_cfg.model_ready_cache_path = e2e_cfg.model_ready_cache_path
        base_cfg.model_ready_cache_root = e2e_cfg.model_ready_cache_root
        base_cfg.drop_field_names = e2e_cfg.drop_field_names
        run_legacy_sparse_v0_mode_comparison(base_cfg, e2e_cfg)


if __name__ == "__main__":
    main()
