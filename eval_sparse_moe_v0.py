from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

import pandas as pd
import torch
import torch.nn.functional as F

from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ngi_e2e_full_pipeline import (
    E2EConfig,
    build_distilled_dataloaders,
    load_distilled_teacher_model,
    safe_div,
)
from ssl_distill_comparison import (
    estimate_hierarchical_moe_flops,
    maybe_drop_fields_from_batch,
    move_batch_to_device,
    set_seed,
    to_jsonable,
)
from utils.flow_batch_components import aggregate_logits_by_flow_tensor
from utils.metrics import calculate_metrics
from utils.model_state import adapt_gat_state_keys


# ==============================
# Global Editable Shortcuts
# ==============================
GLOBAL_DATASET_NAME = "cstnet_tls_1.3"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_RUN_DIR = "./outputs/cstnet_tls_1.3/e2e_run"
GLOBAL_DISTILLED_CKPT_PATH = None
GLOBAL_SPARSE_CKPT_PATH = "./outputs/cstnet_tls_1.3/e2e_run/phase5_sparse_v0_finetune/best_sparse_v0_val_f1.pth"
GLOBAL_PTGD_SPEC_PATH = None


@dataclass
class SparseV0Config:
    dataset_name: str = GLOBAL_DATASET_NAME
    root_path: str = GLOBAL_ROOT_PATH
    config_path: str = GLOBAL_CONFIG_PATH
    run_dir: str = GLOBAL_RUN_DIR
    distilled_ckpt_path: Optional[str] = GLOBAL_DISTILLED_CKPT_PATH
    sparse_ckpt_path: Optional[str] = GLOBAL_SPARSE_CKPT_PATH
    ptgd_spec_path: Optional[str] = GLOBAL_PTGD_SPEC_PATH
    output_subdir: str = "phase5_sparse_v0"

    enabled_layers: tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    drop_field_names: tuple[str, ...] = ("tls.handshake.extensions_server_name",)
    sink_name: str = "__VIRTUAL_SINK__"

    student_hidden_dim: int = 32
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
    run_dir = Path(cfg.run_dir)
    ckpt = Path(cfg.distilled_ckpt_path) if cfg.distilled_ckpt_path else _first_existing(
        [
            run_dir / "phase3_distilled" / "phase3_distilled" / "best_stage_b_val_f1.pth",
            run_dir / "phase3_distilled" / "best_stage_b_val_f1.pth",
        ]
    )
    if ckpt is None:
        candidates = sorted(run_dir.glob("**/best_stage_b_val_f1.pth"))
        ckpt = candidates[-1] if candidates else None
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError(f"Cannot locate distilled checkpoint under: {run_dir}")

    spec = Path(cfg.ptgd_spec_path) if cfg.ptgd_spec_path else _first_existing(
        [
            run_dir / "phase2_ptgd_spec" / f"{cfg.dataset_name}_ptgd_topk5_plusk_noroot_sink.json",
        ]
    )
    if spec is None:
        candidates = sorted(run_dir.glob("**/*ptgd*.json"))
        spec = candidates[-1] if candidates else None
    if spec is None or not spec.exists():
        raise FileNotFoundError(f"Cannot locate PTG-d spec under: {run_dir}")

    sparse_ckpt = Path(cfg.sparse_ckpt_path) if cfg.sparse_ckpt_path else _first_existing(
        [
            run_dir / "phase5_sparse_v1_grouped_finetune" / "best_sparse_v1_val_f1.pth",
            run_dir / "phase5_sparse_v1_grouped_finetune" / "sparse_v1_grouped_finetuned_final.pth",
            run_dir / "phase5_sparse_v0_finetune" / "best_sparse_v0_val_f1.pth",
            run_dir / "phase5_sparse_v0_finetune" / "sparse_v0_finetuned_final.pth",
        ]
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
        enabled_layers=cfg.enabled_layers,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
        drop_field_names=cfg.drop_field_names,
        sink_name=cfg.sink_name,
        student_hidden_dim=int(cfg.student_hidden_dim),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.num_workers),
        persistent_workers=bool(cfg.persistent_workers),
        prefetch_factor=int(cfg.prefetch_factor),
        seed=int(cfg.seed),
        enable_flow_centric_batching=bool(cfg.enable_flow_centric_batching),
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
) -> SparseHierarchicalMoE:
    vocab_path = str(Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml")
    model = SparseHierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=int(cfg.student_hidden_dim),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        expert_gate_noise_std=0.0,
        sparse_mask_mode=str(sparse_mask_mode),
        sparse_dispatch_mode=str(sparse_dispatch_mode),
        renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
        always_keep_experts=list(cfg.always_keep_experts),
    ).to(device)
    obj = torch.load(str(ckpt_path), map_location=device)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    state = adapt_gat_state_keys(state, model.state_dict())
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def evaluate_sparse(model: SparseHierarchicalMoE, loader, device: torch.device, num_classes: int, drop_fields: List[str]) -> Dict[str, Any]:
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
        stats_rows.append(model.get_sparse_stats())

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
            "mean_executed_experts": sum(float(x["num_experts_executed"]) for x in stats_rows) / len(stats_rows),
            "mean_skipped_experts": sum(float(x["num_experts_skipped"]) for x in stats_rows) / len(stats_rows),
            "mean_batch_active_experts": sum(float(x["batch_active_experts_mean"]) for x in stats_rows) / len(stats_rows),
            "mean_presence_skip_ratio": sum(float(x["presence_skip_ratio"]) for x in stats_rows) / len(stats_rows),
            "active_sample_ratio_by_expert": active_ratio_by_expert,
            "num_batches": len(stats_rows),
        }
    else:
        metrics["sparse_stats"] = {}
    return metrics


def row_from_metrics(name: str, metrics: Dict[str, Any], params: int, flops: Optional[float]) -> Dict[str, Any]:
    f1 = metrics.get("f1_macro")
    sparse_stats = metrics.get("sparse_stats", {}) or {}
    return {
        "model": name,
        "accuracy": metrics.get("accuracy"),
        "f1_macro": f1,
        "loss": metrics.get("loss"),
        "params_total": params,
        "forward_flops_per_batch": flops,
        "f1_per_million_params": safe_div(float(f1), params / 1_000_000.0) if f1 is not None else None,
        "f1_per_gflop": safe_div(float(f1), float(flops) / 1_000_000_000.0) if f1 is not None and flops else None,
        "mean_executed_experts": sparse_stats.get("mean_executed_experts"),
        "mean_skipped_experts": sparse_stats.get("mean_skipped_experts"),
        "mean_batch_active_experts": sparse_stats.get("mean_batch_active_experts"),
        "mean_presence_skip_ratio": sparse_stats.get("mean_presence_skip_ratio"),
        "active_sample_ratio_mean": (
            sum((sparse_stats.get("active_sample_ratio_by_expert", {}) or {}).values())
            / max(1, len((sparse_stats.get("active_sample_ratio_by_expert", {}) or {})))
            if sparse_stats.get("active_sample_ratio_by_expert") else None
        ),
    }


def estimate_sparse_grouped_flops(dense_flops: Optional[float], metrics: Dict[str, Any]) -> Optional[float]:
    if dense_flops is None:
        return None
    ratios = (metrics.get("sparse_stats", {}) or {}).get("active_sample_ratio_by_expert", {}) or {}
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


def main() -> None:
    cfg = SparseV0Config()
    set_seed(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir, ckpt_path, sparse_ckpt_path, spec_path = resolve_artifacts(cfg)
    out_dir = run_dir / cfg.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    e2e_cfg = make_e2e_cfg(cfg)
    train_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(e2e_cfg, str(spec_path))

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
            )

    from ngi_e2e_full_pipeline import evaluate_lite_joint

    dense_metrics = evaluate_lite_joint(dense_model, test_loader, device, num_classes, list(cfg.drop_field_names))
    sparse_metrics_by_mode = {
        name: evaluate_sparse(model, test_loader, device, num_classes, list(cfg.drop_field_names))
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
            list(cfg.drop_field_names),
        )

    packets_per_batch = int(cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch)
    flops_rep = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=int(cfg.student_hidden_dim),
        num_heads=int(cfg.num_heads),
        packets_per_batch=packets_per_batch,
        train_multiplier=3.0,
    )
    dense_flops = flops_rep.get("forward_flops_per_batch")
    sparse_flops_by_mode = {}
    for mode, metrics in sparse_metrics_by_mode.items():
        skip_ratio = float(metrics.get("sparse_stats", {}).get("mean_presence_skip_ratio", 0.0))
        if mode.endswith("_grouped"):
            sparse_flops_by_mode[mode] = estimate_sparse_grouped_flops(dense_flops, metrics)
        else:
            sparse_flops_by_mode[mode] = float(dense_flops) * (1.0 - skip_ratio) if dense_flops is not None else None

    dense_params = int(sum(p.numel() for p in dense_model.parameters()))
    rows = [
        row_from_metrics("dense_distilled", dense_metrics, dense_params, dense_flops),
    ]
    for mode, model in sparse_models.items():
        sparse_params = int(sum(p.numel() for p in model.parameters()))
        rows.append(row_from_metrics(f"sparse_v0_{mode}", sparse_metrics_by_mode[mode], sparse_params, sparse_flops_by_mode[mode]))
    pd.DataFrame(rows).to_csv(out_dir / "sparse_v0_summary.csv", index=False)

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "artifacts": {
            "run_dir": str(run_dir),
            "distilled_ckpt_path": str(ckpt_path),
            "sparse_ckpt_path": str(sparse_ckpt_path),
            "ptgd_spec_path": str(spec_path),
        },
        "dense_metrics": dense_metrics,
        "sparse_metrics_by_mode": sparse_metrics_by_mode,
        "consistency": consistency,
        "flops_report": flops_rep,
        "summary_rows": rows,
    }
    (out_dir / "sparse_v0_report.json").write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    print(f"[done] wrote {out_dir / 'sparse_v0_summary.csv'}")
    print(f"[done] wrote {out_dir / 'sparse_v0_report.json'}")


if __name__ == "__main__":
    main()
