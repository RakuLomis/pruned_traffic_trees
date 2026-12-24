from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import gc
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from eval_sparse_moe_v0 import (
    SparseV0Config,
    evaluate_sparse,
    estimate_sparse_grouped_flops,
    load_sparse_model,
    make_e2e_cfg,
    resolve_artifacts,
)
from ngi_e2e_full_pipeline import (
    E2EConfig,
    build_distilled_dataloaders,
    evaluate_lite_joint,
    load_distilled_teacher_model,
    safe_div,
)
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ssl_distill_comparison import (
    estimate_hierarchical_moe_flops,
    maybe_drop_fields_from_batch,
    move_batch_to_device,
    set_seed,
    to_jsonable,
)
from utils.flow_batch_components import aggregate_logits_by_flow_tensor
from utils.model_state import adapt_gat_state_keys

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is optional for portability.
    psutil = None


# ==============================
# Global Editable Shortcuts
# ==============================
GLOBAL_DATASET_NAME = "cstnet_tls_1.3"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_RUN_DIR = "./outputs/cstnet_tls_1.3/sparse_e2e"

GLOBAL_SPARSE_FULL_CKPT_PATH = None
GLOBAL_DISTILLED_CKPT_PATH = None
GLOBAL_SPARSE_CKPT_PATH = None
GLOBAL_SPARSE_LITE_CKPT_PATH = None
GLOBAL_PTGD_SPEC_PATH = None


@dataclass
class CPUSparseMoEConfig:
    dataset_name: str = GLOBAL_DATASET_NAME
    root_path: str = GLOBAL_ROOT_PATH
    config_path: str = GLOBAL_CONFIG_PATH
    run_dir: str = GLOBAL_RUN_DIR
    sparse_full_ckpt_path: Optional[str] = GLOBAL_SPARSE_FULL_CKPT_PATH
    distilled_ckpt_path: Optional[str] = GLOBAL_DISTILLED_CKPT_PATH
    sparse_ckpt_path: Optional[str] = GLOBAL_SPARSE_CKPT_PATH
    sparse_lite_ckpt_path: Optional[str] = GLOBAL_SPARSE_LITE_CKPT_PATH
    ptgd_spec_path: Optional[str] = GLOBAL_PTGD_SPEC_PATH
    output_subdir: str = "cpu_sparse_moe_benchmark"

    enabled_layers: Tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    drop_field_names: Tuple[str, ...] = ("tls.handshake.extensions_server_name",)
    sink_name: str = "__VIRTUAL_SINK__"

    student_hidden_dim: int = 32
    teacher_hidden_dim: int = 128
    lite_d_lite: int = 20
    lite_lambda_emb: float = 0.05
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
    always_keep_experts: Tuple[str, ...] = ("ip", "tcp_core")

    cpu_num_threads: int = 4
    warmup_steps: int = 20
    bench_steps: int = 100
    run_metrics_eval: bool = True
    benchmark_e2e_sparse_pipeline: bool = True


@dataclass(frozen=True)
class BenchmarkRuntimeConfig:
    warmup_steps: int = 20
    bench_steps: int = 100
    cpu_num_threads: int = 4
    cpu_num_interop_threads: int = 1


USER_SETTINGS: Dict[str, Any] = {
    "dataset_name": GLOBAL_DATASET_NAME,
    "root_path": GLOBAL_ROOT_PATH,
    "config_path": GLOBAL_CONFIG_PATH,
    "run_dir": GLOBAL_RUN_DIR,
    "sparse_full_ckpt_path": GLOBAL_SPARSE_FULL_CKPT_PATH,
    "distilled_ckpt_path": GLOBAL_DISTILLED_CKPT_PATH,
    "sparse_ckpt_path": GLOBAL_SPARSE_CKPT_PATH,
    "sparse_lite_ckpt_path": GLOBAL_SPARSE_LITE_CKPT_PATH,
    "ptgd_spec_path": GLOBAL_PTGD_SPEC_PATH,
    "output_subdir": "cpu_sparse_moe_benchmark",
    "enabled_layers": ["ip", "tcp", "tls"],
    "use_ip_address": False,
    "use_mac_address": False,
    "use_port": False,
    "drop_field_names": ["tls.handshake.extensions_server_name"],
    "sink_name": "__VIRTUAL_SINK__",
    "student_hidden_dim": 32,
    "teacher_hidden_dim": 128,
    "lite_d_lite": 20,
    "lite_lambda_emb": 0.05,
    "num_heads": 4,
    "dropout_rate": 0.1,
    "batch_size": 1024,
    "num_workers": 0,
    "persistent_workers": False,
    "prefetch_factor": 2,
    "seed": 42,
    "enable_flow_centric_batching": True,
    "flow_micro_packets_per_flow": 32,
    "flow_macro_flows_per_batch": 32,
    "sparse_mask_mode": "presence_mask",
    "sparse_dispatch_mode": "grouped",
    "renormalize_sparse_weights": False,
    "always_keep_experts": ["ip", "tcp_core"],
    "cpu_num_threads": 4,
    "warmup_steps": 20,
    "bench_steps": 100,
    "run_metrics_eval": True,
    "benchmark_e2e_sparse_pipeline": True,
}


def build_cfg(settings: Dict[str, Any]) -> CPUSparseMoEConfig:
    cfg = CPUSparseMoEConfig()
    for key, value in settings.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    if isinstance(cfg.enabled_layers, list):
        cfg.enabled_layers = tuple(str(x) for x in cfg.enabled_layers)
    if isinstance(cfg.drop_field_names, list):
        cfg.drop_field_names = tuple(str(x) for x in cfg.drop_field_names)
    if isinstance(cfg.always_keep_experts, list):
        cfg.always_keep_experts = tuple(str(x) for x in cfg.always_keep_experts)
    return cfg


def to_sparse_cfg(cfg: CPUSparseMoEConfig) -> SparseV0Config:
    return SparseV0Config(
        dataset_name=cfg.dataset_name,
        root_path=cfg.root_path,
        config_path=cfg.config_path,
        run_dir=cfg.run_dir,
        distilled_ckpt_path=cfg.distilled_ckpt_path,
        sparse_ckpt_path=cfg.sparse_ckpt_path,
        ptgd_spec_path=cfg.ptgd_spec_path,
        output_subdir=cfg.output_subdir,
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
        renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
        always_keep_experts=cfg.always_keep_experts,
    )


def configure_cpu_runtime(cfg: CPUSparseMoEConfig) -> None:
    threads = int(max(1, cfg.cpu_num_threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        # PyTorch only allows this before parallel work starts; safe to ignore.
        pass


def count_params(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def memory_snapshot() -> Dict[str, Optional[float]]:
    if psutil is None:
        return {"rss_mb": None}
    proc = psutil.Process(os.getpid())
    return {"rss_mb": float(proc.memory_info().rss / (1024.0 * 1024.0))}


def summarize_benchmark_samples(
    latency_ms: List[float],
    packet_counts: List[int],
    flow_counts: List[int],
) -> Dict[str, Any]:
    if not (len(latency_ms) == len(packet_counts) == len(flow_counts)):
        raise ValueError("latency_ms, packet_counts, and flow_counts must have equal lengths")

    arr = np.asarray(latency_ms, dtype=np.float64)
    seconds = float(arr.sum() / 1000.0) if arr.size else 0.0
    return {
        "latency_ms": {
            "p50": float(np.percentile(arr, 50)) if arr.size else None,
            "p90": float(np.percentile(arr, 90)) if arr.size else None,
            "p95": float(np.percentile(arr, 95)) if arr.size else None,
            "p99": float(np.percentile(arr, 99)) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
        },
        "throughput": {
            "flows_per_sec": float(sum(flow_counts) / seconds) if seconds > 0.0 else None,
            "packets_per_sec": float(sum(packet_counts) / seconds) if seconds > 0.0 else None,
        },
        "raw": {
            "latency_ms": list(latency_ms),
            "packet_counts": list(packet_counts),
            "flow_counts": list(flow_counts),
        },
    }


def collect_cpu_runtime_metadata() -> Dict[str, Any]:
    cpu_model = (
        platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER")
        or os.environ.get("PROCESSOR_ARCHITECTURE")
        or None
    )
    return {
        "cpu_model": cpu_model,
        "pytorch_version": torch.__version__,
        "num_threads": int(torch.get_num_threads()),
        "num_interop_threads": int(torch.get_num_interop_threads()),
        "power_mode": None,
    }


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def lambda_tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


def resolve_e2e_artifacts(cfg: CPUSparseMoEConfig) -> Dict[str, Optional[Path]]:
    run_dir = Path(cfg.run_dir)
    full_ckpt = Path(cfg.sparse_full_ckpt_path) if cfg.sparse_full_ckpt_path else first_existing(
        [
            run_dir / "phase0_sparse_full" / "phase0_sparse_full" / "best_stage_b_val_f1.pth",
            run_dir / "phase0_sparse_full" / "best_stage_b_val_f1.pth",
        ]
    )
    if full_ckpt is None:
        matches = sorted((run_dir / "phase0_sparse_full").glob("**/best_stage_b_val_f1.pth")) if (run_dir / "phase0_sparse_full").exists() else []
        full_ckpt = matches[-1] if matches else None

    dist_ckpt = Path(cfg.sparse_ckpt_path or cfg.distilled_ckpt_path) if (cfg.sparse_ckpt_path or cfg.distilled_ckpt_path) else first_existing(
        [
            run_dir / "phase3_sparse_distilled" / "phase3_sparse_distilled" / "best_stage_b_val_f1.pth",
            run_dir / "phase3_sparse_distilled" / "best_stage_b_val_f1.pth",
            run_dir / "phase3_distilled" / "phase3_distilled" / "best_stage_b_val_f1.pth",
            run_dir / "phase3_distilled" / "best_stage_b_val_f1.pth",
        ]
    )
    if dist_ckpt is None:
        matches = sorted(run_dir.glob("phase3*/*/best_stage_b_val_f1.pth"))
        dist_ckpt = matches[-1] if matches else None

    spec = Path(cfg.ptgd_spec_path) if cfg.ptgd_spec_path else first_existing(
        [
            run_dir / "phase2_ptgd_spec" / f"{cfg.dataset_name}_ptgd_topk5_plusk_noroot_sink.json",
        ]
    )
    if spec is None:
        matches = sorted((run_dir / "phase2_ptgd_spec").glob("*ptgd*.json")) if (run_dir / "phase2_ptgd_spec").exists() else []
        spec = matches[-1] if matches else None

    lite_ckpt = Path(cfg.sparse_lite_ckpt_path) if cfg.sparse_lite_ckpt_path else first_existing(
        [
            run_dir / "phase4_sparse_lite_joint_kd" / f"lite_joint_kd_d{int(cfg.lite_d_lite)}_emb{lambda_tag(cfg.lite_lambda_emb)}_deploy.pth",
            run_dir / "phase4_lite_joint_kd" / f"lite_joint_kd_d{int(cfg.lite_d_lite)}_emb{lambda_tag(cfg.lite_lambda_emb)}_deploy.pth",
        ]
    )
    if lite_ckpt is None:
        for base in [run_dir / "phase4_sparse_lite_joint_kd", run_dir / "phase4_lite_joint_kd"]:
            if base.exists():
                matches = sorted(base.glob(f"lite_joint_kd_d{int(cfg.lite_d_lite)}_emb*_deploy.pth"))
                if matches:
                    lite_ckpt = matches[-1]
                    break

    return {
        "run_dir": run_dir,
        "sparse_full_ckpt": full_ckpt,
        "sparse_distilled_ckpt": dist_ckpt,
        "ptgd_spec": spec,
        "sparse_lite_ckpt": lite_ckpt,
    }


def make_cpu_e2e_cfg(cfg: CPUSparseMoEConfig, hidden_dim: int) -> E2EConfig:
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
        student_hidden_dim=int(hidden_dim),
        teacher_hidden_dim=int(cfg.teacher_hidden_dim),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        batch_size=int(cfg.batch_size),
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=int(cfg.prefetch_factor),
        seed=int(cfg.seed),
        enable_flow_centric_batching=bool(cfg.enable_flow_centric_batching),
        flow_micro_packets_per_flow=int(cfg.flow_micro_packets_per_flow),
        flow_macro_flows_per_batch=int(cfg.flow_macro_flows_per_batch),
    )


def load_sparse_checkpoint_model(
    cfg: CPUSparseMoEConfig,
    train_ds,
    num_classes: int,
    device: torch.device,
    ckpt_path: Path,
    hidden_dim: int,
) -> SparseHierarchicalMoE:
    vocab_path = str(Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml")
    model = SparseHierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=int(hidden_dim),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        expert_gate_noise_std=0.0,
        sparse_mask_mode=str(cfg.sparse_mask_mode),
        sparse_dispatch_mode=str(cfg.sparse_dispatch_mode),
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
def benchmark_condition(
    model: torch.nn.Module,
    dataloader,
    num_classes: int,
    drop_fields: List[str],
    runtime: BenchmarkRuntimeConfig,
    condition_id: str,
    seed: int,
    repeat_id: int,
    checkpoint_sha256: str,
) -> Dict[str, Any]:
    torch.set_num_threads(int(max(1, runtime.cpu_num_threads)))
    try:
        torch.set_num_interop_threads(int(max(1, runtime.cpu_num_interop_threads)))
    except RuntimeError:
        # PyTorch only permits changing this before parallel work starts.
        pass

    model.eval()
    proc = psutil.Process(os.getpid()) if psutil is not None else None
    rss_before = int(proc.memory_info().rss) if proc is not None else None
    rss_peak = int(rss_before) if rss_before is not None else None

    timings_ms: List[float] = []
    packet_counts: List[int] = []
    flow_counts: List[int] = []
    executed_counts_by_batch: List[Dict[str, int]] = []
    accumulated_executed_counts: Dict[str, int] = {}
    seen_steps = 0
    warmup_steps = int(max(0, runtime.warmup_steps))
    bench_steps = int(max(1, runtime.bench_steps))
    target_steps = warmup_steps + bench_steps
    pbar = tqdm(total=target_steps, desc=f"[{condition_id}] CPU perf", leave=True)

    while seen_steps < target_steps:
        yielded_batch = False
        for batch in dataloader:
            yielded_batch = True
            batch = move_batch_to_device(batch, torch.device("cpu"))
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_fields)
            any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            if flow_ids is None:
                raise RuntimeError("flow_ids missing from flow-centric batch.")

            t0 = time.perf_counter()
            logits, _ = model(batch)
            flow_logits, flow_labels, _ = aggregate_logits_by_flow_tensor(
                packet_logits=logits,
                packet_labels=labels,
                flow_ids=flow_ids,
                num_classes=num_classes,
                method="mean_logits",
            )
            t1 = time.perf_counter()

            if (
                flow_logits.size(0) > 0
                and seen_steps >= warmup_steps
                and len(timings_ms) < bench_steps
            ):
                timings_ms.append((t1 - t0) * 1000.0)
                packet_counts.append(int(labels.size(0)))
                flow_counts.append(int(flow_labels.size(0)))

                get_sparse_stats = getattr(model, "get_sparse_stats", None)
                sparse_stats = get_sparse_stats() if callable(get_sparse_stats) else {}
                executed_counts = {
                    str(name): int(count)
                    for name, count in (
                        (sparse_stats or {}).get("executed_sample_count_by_expert", {}) or {}
                    ).items()
                }
                executed_counts_by_batch.append(executed_counts)
                for name, count in executed_counts.items():
                    accumulated_executed_counts[name] = accumulated_executed_counts.get(name, 0) + count

            seen_steps += 1
            pbar.update(1)
            if proc is not None:
                rss_now = int(proc.memory_info().rss)
                rss_peak = max(int(rss_peak), rss_now) if rss_peak is not None else rss_now
            if seen_steps >= target_steps:
                break
        if not yielded_batch:
            pbar.close()
            raise RuntimeError("benchmark dataloader yielded no batches")
    pbar.close()

    rss_after = int(proc.memory_info().rss) if proc is not None else None
    result = summarize_benchmark_samples(timings_ms, packet_counts, flow_counts)
    result.update({
        "condition_id": str(condition_id),
        "seed": int(seed),
        "repeat_id": int(repeat_id),
        "checkpoint_sha256": str(checkpoint_sha256),
        "runtime": asdict(runtime),
        "runtime_metadata": collect_cpu_runtime_metadata(),
        "timing_samples": len(timings_ms),
        "memory_rss": {
            "before_mb": None if rss_before is None else float(rss_before / (1024.0 * 1024.0)),
            "peak_mb": None if rss_peak is None else float(rss_peak / (1024.0 * 1024.0)),
            "after_mb": None if rss_after is None else float(rss_after / (1024.0 * 1024.0)),
            "delta_peak_mb": (
                None
                if rss_before is None or rss_peak is None
                else float((rss_peak - rss_before) / (1024.0 * 1024.0))
            ),
        },
        "sparse_stats": {
            "num_batches": len(executed_counts_by_batch),
            "executed_sample_count_by_expert": accumulated_executed_counts,
        },
    })
    result["raw"]["executed_sample_count_by_expert"] = executed_counts_by_batch
    return result


@torch.no_grad()
def benchmark_model(
    model: torch.nn.Module,
    dataloader,
    num_classes: int,
    drop_fields: List[str],
    warmup_steps: int,
    bench_steps: int,
    tag: str,
) -> Dict[str, Any]:
    result = benchmark_condition(
        model=model,
        dataloader=dataloader,
        num_classes=num_classes,
        drop_fields=drop_fields,
        runtime=BenchmarkRuntimeConfig(warmup_steps, bench_steps),
        condition_id=tag,
        seed=0,
        repeat_id=0,
        checkpoint_sha256="legacy-untracked",
    )
    return {
        "latency_ms": result["latency_ms"],
        "throughput": result["throughput"],
        "timing_samples": result["timing_samples"],
        "memory_rss": result["memory_rss"],
    }


def dense_flops_for_cfg(cfg: CPUSparseMoEConfig, train_ds) -> Optional[float]:
    return flops_for_graphs(cfg, train_ds, int(cfg.student_hidden_dim))


def flops_for_graphs(cfg: CPUSparseMoEConfig, train_ds, hidden_dim: int) -> Optional[float]:
    packets_per_batch = int(max(1, cfg.flow_micro_packets_per_flow) * max(1, cfg.flow_macro_flows_per_batch))
    flops_report = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=int(hidden_dim),
        num_heads=int(cfg.num_heads),
        packets_per_batch=packets_per_batch,
        train_multiplier=3.0,
    )
    return flops_report.get("forward_flops_per_batch")


def flatten_row(
    model_name: str,
    metrics: Optional[Dict[str, Any]],
    perf: Dict[str, Any],
    params_total: int,
    flops: Optional[float],
    dense_equivalent_flops: Optional[float] = None,
) -> Dict[str, Any]:
    metrics = metrics or {}
    f1 = metrics.get("f1_macro")
    sparse_stats = metrics.get("sparse_stats", {}) or {}
    return {
        "model": model_name,
        "accuracy": metrics.get("accuracy"),
        "f1_macro": f1,
        "loss": metrics.get("loss"),
        "params_total": int(params_total),
        "forward_flops_per_batch": flops,
        "effective_sparse_flops_per_batch": flops,
        "dense_equivalent_flops_per_batch": dense_equivalent_flops if dense_equivalent_flops is not None else flops,
        "f1_per_million_params": safe_div(float(f1), params_total / 1_000_000.0) if f1 is not None else None,
        "f1_per_gflop": safe_div(float(f1), float(flops) / 1_000_000_000.0) if f1 is not None and flops else None,
        "latency_p50_ms": perf["latency_ms"].get("p50"),
        "latency_p90_ms": perf["latency_ms"].get("p90"),
        "latency_p95_ms": perf["latency_ms"].get("p95"),
        "latency_p99_ms": perf["latency_ms"].get("p99"),
        "latency_mean_ms": perf["latency_ms"].get("mean"),
        "throughput_flows_per_sec": perf["throughput"].get("flows_per_sec"),
        "throughput_packets_per_sec": perf["throughput"].get("packets_per_sec"),
        "rss_peak_mb": perf["memory_rss"].get("peak_mb"),
        "rss_delta_peak_mb": perf["memory_rss"].get("delta_peak_mb"),
        "timing_samples": perf.get("timing_samples"),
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


def release_model(model: Optional[torch.nn.Module]) -> None:
    if model is not None:
        del model
    gc.collect()


def benchmark_case(
    cfg: CPUSparseMoEConfig,
    model_name: str,
    model: torch.nn.Module,
    test_loader,
    num_classes: int,
    dense_equiv_flops: Optional[float],
    run_metrics_eval: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    params = count_params(model)
    if run_metrics_eval:
        metrics = evaluate_sparse(model, test_loader, torch.device("cpu"), num_classes, list(cfg.drop_field_names))
    else:
        metrics = None
    effective_flops = estimate_sparse_grouped_flops(dense_equiv_flops, metrics or {})
    perf = benchmark_model(
        model,
        test_loader,
        num_classes,
        list(cfg.drop_field_names),
        int(cfg.warmup_steps),
        int(cfg.bench_steps),
        model_name,
    )
    row = flatten_row(model_name, metrics, perf, params, effective_flops, dense_equiv_flops)
    report = {
        "metrics": metrics,
        "performance": perf,
        "params_total": params,
        "dense_equivalent_flops_per_batch": dense_equiv_flops,
        "effective_sparse_flops_per_batch": effective_flops,
    }
    return row, report


def run_e2e_sparse_benchmark(cfg: CPUSparseMoEConfig, out_dir: Path) -> Optional[Dict[str, Any]]:
    artifacts = resolve_e2e_artifacts(cfg)
    run_dir = artifacts["run_dir"]
    spec_path = artifacts["ptgd_spec"]
    if spec_path is None or not spec_path.exists():
        return None

    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "mode": "sparse_e2e",
        "artifacts": {k: str(v) if v is not None else None for k, v in artifacts.items()},
        "models": {},
    }

    if artifacts["sparse_full_ckpt"] is not None and artifacts["sparse_full_ckpt"].exists():
        full_cfg = make_cpu_e2e_cfg(cfg, int(cfg.teacher_hidden_dim))
        train_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(full_cfg, None)
        dense_equiv = flops_for_graphs(cfg, train_ds, int(cfg.teacher_hidden_dim))
        model = load_sparse_checkpoint_model(cfg, train_ds, num_classes, torch.device("cpu"), artifacts["sparse_full_ckpt"], int(cfg.teacher_hidden_dim))
        row, model_report = benchmark_case(cfg, "sparse_full_cpu", model, test_loader, num_classes, dense_equiv, cfg.run_metrics_eval)
        rows.append(row)
        report["models"]["sparse_full_cpu"] = model_report
        release_model(model)
        del train_ds, test_loader
        gc.collect()

    if artifacts["sparse_distilled_ckpt"] is not None and artifacts["sparse_distilled_ckpt"].exists():
        dist_cfg = make_cpu_e2e_cfg(cfg, int(cfg.student_hidden_dim))
        train_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(dist_cfg, str(spec_path))
        dense_equiv = flops_for_graphs(cfg, train_ds, int(cfg.student_hidden_dim))
        model = load_sparse_checkpoint_model(cfg, train_ds, num_classes, torch.device("cpu"), artifacts["sparse_distilled_ckpt"], int(cfg.student_hidden_dim))
        row, model_report = benchmark_case(cfg, "sparse_distilled_cpu", model, test_loader, num_classes, dense_equiv, cfg.run_metrics_eval)
        rows.append(row)
        report["models"]["sparse_distilled_cpu"] = model_report
        release_model(model)

        if artifacts["sparse_lite_ckpt"] is not None and artifacts["sparse_lite_ckpt"].exists():
            lite_dense_equiv = flops_for_graphs(cfg, train_ds, int(cfg.lite_d_lite))
            lite_model = load_sparse_checkpoint_model(cfg, train_ds, num_classes, torch.device("cpu"), artifacts["sparse_lite_ckpt"], int(cfg.lite_d_lite))
            row, model_report = benchmark_case(cfg, "sparse_lite_cpu", lite_model, test_loader, num_classes, lite_dense_equiv, cfg.run_metrics_eval)
            rows.append(row)
            report["models"]["sparse_lite_cpu"] = model_report
            release_model(lite_model)
        del train_ds, test_loader
        gc.collect()

    if not rows:
        return None

    summary_csv = out_dir / "cpu_sparse_e2e_summary.csv"
    report_json = out_dir / "cpu_sparse_e2e_report.json"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    report["outputs"] = {"summary_csv": str(summary_csv), "report_json": str(report_json)}
    report_json.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    cfg = build_cfg(USER_SETTINGS)
    configure_cpu_runtime(cfg)
    set_seed(int(cfg.seed), deterministic=False)
    device = torch.device("cpu")

    sparse_cfg = to_sparse_cfg(cfg)
    if cfg.benchmark_e2e_sparse_pipeline:
        run_dir = Path(cfg.run_dir)
        out_dir = run_dir / cfg.output_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        e2e_report = run_e2e_sparse_benchmark(cfg, out_dir)
        if e2e_report is not None:
            print(f"[CPU Sparse MoE] Wrote E2E summary: {e2e_report['outputs']['summary_csv']}")
            print(f"[CPU Sparse MoE] Wrote E2E report:  {e2e_report['outputs']['report_json']}")
            return

    run_dir, dense_ckpt_path, sparse_ckpt_path, spec_path = resolve_artifacts(sparse_cfg)
    out_dir = run_dir / cfg.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    e2e_cfg = make_e2e_cfg(sparse_cfg)
    e2e_cfg.num_workers = 0
    e2e_cfg.persistent_workers = False
    train_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(e2e_cfg, str(spec_path))

    dense_flops = dense_flops_for_cfg(cfg, train_ds)
    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "config": asdict(cfg),
        "artifacts": {
            "run_dir": str(run_dir),
            "distilled_ckpt_path": str(dense_ckpt_path),
            "sparse_ckpt_path": str(sparse_ckpt_path),
            "ptgd_spec_path": str(spec_path),
        },
        "cpu_runtime": {
            "num_threads": torch.get_num_threads(),
            "initial_memory": memory_snapshot(),
        },
        "models": {},
    }

    dense_model = load_distilled_teacher_model(e2e_cfg, train_ds, num_classes, device, dense_ckpt_path)
    dense_params = count_params(dense_model)
    dense_metrics = (
        evaluate_lite_joint(dense_model, test_loader, device, num_classes, list(cfg.drop_field_names))
        if cfg.run_metrics_eval
        else None
    )
    dense_perf = benchmark_model(
        dense_model,
        test_loader,
        num_classes,
        list(cfg.drop_field_names),
        int(cfg.warmup_steps),
        int(cfg.bench_steps),
        "dense_distilled",
    )
    rows.append(flatten_row("dense_distilled_cpu", dense_metrics, dense_perf, dense_params, dense_flops))
    report["models"]["dense_distilled_cpu"] = {
        "metrics": dense_metrics,
        "performance": dense_perf,
        "params_total": dense_params,
        "forward_flops_per_batch": dense_flops,
    }
    release_model(dense_model)

    sparse_model = load_sparse_model(
        sparse_cfg,
        train_ds,
        num_classes,
        device,
        sparse_ckpt_path,
        sparse_mask_mode=cfg.sparse_mask_mode,
        sparse_dispatch_mode=cfg.sparse_dispatch_mode,
    )
    sparse_params = count_params(sparse_model)
    if cfg.run_metrics_eval:
        from eval_sparse_moe_v0 import evaluate_sparse

        sparse_metrics = evaluate_sparse(sparse_model, test_loader, device, num_classes, list(cfg.drop_field_names))
    else:
        sparse_metrics = None
    sparse_flops = estimate_sparse_grouped_flops(dense_flops, sparse_metrics or {})
    sparse_perf = benchmark_model(
        sparse_model,
        test_loader,
        num_classes,
        list(cfg.drop_field_names),
        int(cfg.warmup_steps),
        int(cfg.bench_steps),
        f"sparse_{cfg.sparse_dispatch_mode}",
    )
    rows.append(flatten_row(f"sparse_{cfg.sparse_dispatch_mode}_cpu", sparse_metrics, sparse_perf, sparse_params, sparse_flops))
    report["models"][f"sparse_{cfg.sparse_dispatch_mode}_cpu"] = {
        "metrics": sparse_metrics,
        "performance": sparse_perf,
        "params_total": sparse_params,
        "forward_flops_per_batch": sparse_flops,
    }
    release_model(sparse_model)

    summary_csv = out_dir / "cpu_sparse_summary.csv"
    report_json = out_dir / "cpu_sparse_report.json"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    report["outputs"] = {
        "summary_csv": str(summary_csv),
        "report_json": str(report_json),
    }
    report_json.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[CPU Sparse MoE] Wrote summary: {summary_csv}")
    print(f"[CPU Sparse MoE] Wrote report:  {report_json}")


if __name__ == "__main__":
    main()
