from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from eval_sparse_moe_v0 import (
    SparseV0Config,
    estimate_sparse_grouped_flops,
    evaluate_sparse,
    load_sparse_model,
    make_e2e_cfg,
    resolve_artifacts,
)
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ngi_e2e_full_pipeline import (
    E2EConfig,
    build_distilled_dataloaders,
    evaluate_lite_joint,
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

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is optional for portability.
    psutil = None


# ==============================
# Global Editable Shortcuts (U1 Defaults)
# Edit paths in `configs/unified_cross_dataset_u1_config.yaml` (`paths:` block)
# ==============================
GLOBAL_U1_CONFIG_PATH = str(DEFAULT_U1_CONFIG_PATH.as_posix())
GLOBAL_DATASET_NAME = "cstnet_tls_1.3_tls_core_v2"
GLOBAL_ROOT_PATH = "./data/processed"
GLOBAL_CONFIG_PATH = "./Data/fields_embedding_configs_v1.yaml"
GLOBAL_RUN_DIR = "./outputs/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline"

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
    vocab_path_override: Optional[str] = None
    include_field_names: Optional[Tuple[str, ...]] = None
    include_label_names: Optional[Tuple[str, ...]] = None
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
    drop_field_names: Tuple[str, ...] = (*DEFAULT_DROP_FIELD_NAMES, "ip.id")
    sink_name: str = "__VIRTUAL_SINK__"

    student_hidden_dim: int = 32
    teacher_hidden_dim: int = 128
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
    always_keep_experts: Tuple[str, ...] = ("ip", "tcp_core")
    collect_bench_runtime_stats: bool = False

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
    "vocab_path_override": None,
    "include_field_names": None,
    "include_label_names": None,
    "dataset_backend": "npz",
    "model_ready_cache_path": None,
    "model_ready_cache_root": "./data/processed/model_ready_cache",
    "model_ready_cache_policy": "require",
    "packet_selection_policy": "first_n",
    "data_quality_audit_path": None,
    "require_data_quality_audit": True,
    "ssl_mask_semantics": "zero_legacy",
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
    "drop_field_names": [*DEFAULT_DROP_FIELD_NAMES, "ip.id"],
    "sink_name": "__VIRTUAL_SINK__",
    "student_hidden_dim": 32,
    "teacher_hidden_dim": 128,
    "lite_d_lite": 20,
    "lite_lambda_emb": 0.0,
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
    "collect_bench_runtime_stats": False,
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
    if isinstance(cfg.include_field_names, list):
        cfg.include_field_names = tuple(str(x) for x in cfg.include_field_names)
    if isinstance(cfg.include_label_names, list):
        cfg.include_label_names = tuple(str(x) for x in cfg.include_label_names)
    if isinstance(cfg.always_keep_experts, list):
        cfg.always_keep_experts = tuple(str(x) for x in cfg.always_keep_experts)
    return cfg


def to_sparse_cfg(cfg: CPUSparseMoEConfig) -> SparseV0Config:
    return SparseV0Config(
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
        run_dir=cfg.run_dir,
        full_ckpt_path=cfg.sparse_full_ckpt_path,
        distilled_ckpt_path=cfg.distilled_ckpt_path,
        sparse_ckpt_path=cfg.sparse_ckpt_path,
        lite_ckpt_path=cfg.sparse_lite_ckpt_path,
        ptgd_spec_path=cfg.ptgd_spec_path,
        output_subdir=cfg.output_subdir,
        enabled_layers=cfg.enabled_layers,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
        drop_field_names=cfg.drop_field_names,
        sink_name=cfg.sink_name,
        teacher_hidden_dim=int(cfg.teacher_hidden_dim),
        student_hidden_dim=int(cfg.student_hidden_dim),
        lite_d_lite=int(cfg.lite_d_lite),
        lite_lambda_emb=float(cfg.lite_lambda_emb),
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
        sparse_mask_mode=str(cfg.sparse_mask_mode),
        sparse_dispatch_mode=str(cfg.sparse_dispatch_mode),
        renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
        always_keep_experts=cfg.always_keep_experts,
    )


def configure_cpu_runtime(cfg: CPUSparseMoEConfig) -> None:
    threads = int(max(1, cfg.cpu_num_threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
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
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)) if arr.size else None,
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
    resolved = resolve_ptt_family_artifacts(
        cfg.run_dir,
        dataset_name=cfg.dataset_name,
        full_ckpt_path=cfg.sparse_full_ckpt_path,
        distilled_ckpt_path=(cfg.sparse_ckpt_path or cfg.distilled_ckpt_path),
        lite_ckpt_path=cfg.sparse_lite_ckpt_path,
        ptgd_spec_path=cfg.ptgd_spec_path,
        d_lite=int(cfg.lite_d_lite),
        lambda_emb=float(cfg.lite_lambda_emb),
    )
    return {
        "run_dir": resolved["run_dir"],
        "sparse_full_ckpt": resolved["full_ckpt"],
        "sparse_distilled_ckpt": resolved["distilled_ckpt"],
        "ptgd_spec": resolved["ptgd_spec"],
        "sparse_lite_ckpt": resolved["lite_ckpt"],
    }


def make_cpu_e2e_cfg(cfg: CPUSparseMoEConfig, hidden_dim: int) -> E2EConfig:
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
        student_hidden_dim=int(hidden_dim),
        teacher_hidden_dim=int(cfg.teacher_hidden_dim),
        fixed_lite_d_lite=int(cfg.lite_d_lite),
        fixed_lite_lambda_emb=float(cfg.lite_lambda_emb),
        num_heads=int(cfg.num_heads),
        dropout_rate=float(cfg.dropout_rate),
        batch_size=int(cfg.batch_size),
        num_workers=0,
        model_ready_num_workers=0,
        persistent_workers=False,
        prefetch_factor=int(cfg.prefetch_factor),
        seed=int(cfg.seed),
        enable_flow_centric_batching=bool(cfg.enable_flow_centric_batching),
        enable_dynamic_flow_working_set=False,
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
    e2e_cfg = make_cpu_e2e_cfg(cfg, hidden_dim)
    model, _ = load_ptt_family_sparse_model(
        e2e_cfg=e2e_cfg,
        dataset_obj=train_ds,
        num_classes=num_classes,
        ckpt_path=ckpt_path,
        device=device,
        fallback_hidden_dim=int(hidden_dim),
        sparse_mask_mode=str(cfg.sparse_mask_mode),
        sparse_dispatch_mode=str(cfg.sparse_dispatch_mode),
        renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
        always_keep_experts=cfg.always_keep_experts,
        collect_runtime_stats=bool(cfg.collect_bench_runtime_stats),
    )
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
    cpu_num_threads: int = 4,
) -> Dict[str, Any]:
    result = benchmark_condition(
        model=model,
        dataloader=dataloader,
        num_classes=num_classes,
        drop_fields=drop_fields,
        runtime=BenchmarkRuntimeConfig(warmup_steps, bench_steps, cpu_num_threads=cpu_num_threads),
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
    hidden_dim: Optional[int] = None,
) -> Dict[str, Any]:
    metrics = metrics or {}
    f1 = metrics.get("f1_macro")
    sparse_stats = metrics.get("sparse_stats", {}) or {}
    return {
        "model": model_name,
        "hidden_dim": hidden_dim,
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
        "latency_iqr_ms": perf["latency_ms"].get("iqr"),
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
    dataset_obj,
    test_loader,
    num_classes: int,
    hidden_dim: int,
    run_metrics_eval: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    params = count_params(model)
    if run_metrics_eval:
        metrics = evaluate_sparse(model, test_loader, torch.device("cpu"), num_classes, list(cfg.drop_field_names))
    else:
        metrics = None

    packets_per_batch = int(max(1, cfg.flow_micro_packets_per_flow) * max(1, cfg.flow_macro_flows_per_batch))
    flops_info = compute_exact_sparse_flops(
        expert_graphs=dataset_obj.expert_graphs,
        hidden_dim=int(hidden_dim),
        num_heads=int(cfg.num_heads),
        packets_per_batch=packets_per_batch,
        metrics=metrics,
    )
    dense_equiv_flops = flops_info["dense_equivalent_flops_per_batch"]
    effective_flops = flops_info["effective_sparse_flops_per_batch"]

    # Disable runtime-stats dict allocations during pure latency benchmarking unless requested.
    if hasattr(model, "collect_runtime_stats"):
        model.collect_runtime_stats = bool(cfg.collect_bench_runtime_stats)

    perf = benchmark_model(
        model,
        test_loader,
        num_classes,
        list(cfg.drop_field_names),
        int(cfg.warmup_steps),
        int(cfg.bench_steps),
        model_name,
        cpu_num_threads=int(cfg.cpu_num_threads),
    )
    row = flatten_row(
        model_name,
        metrics,
        perf,
        params,
        effective_flops,
        dense_equiv_flops,
        hidden_dim=int(hidden_dim),
    )
    report = {
        "hidden_dim": int(hidden_dim),
        "metrics": metrics,
        "performance": perf,
        "params_total": params,
        "dense_equivalent_flops_per_batch": dense_equiv_flops,
        "effective_sparse_flops_per_batch": effective_flops,
    }
    return row, report


def run_e2e_sparse_benchmark(
    cfg: CPUSparseMoEConfig,
    out_dir: Path,
    *,
    models_to_bench: Sequence[str] = VALID_PTT_ROLES,
) -> Optional[Dict[str, Any]]:
    artifacts = resolve_e2e_artifacts(cfg)
    requested_roles = [r.strip().lower() for r in models_to_bench]
    spec_path = artifacts["ptgd_spec"]

    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "mode": "sparse_e2e",
        "dataset_name": cfg.dataset_name,
        "dataset_backend": cfg.dataset_backend,
        "drop_field_names": list(cfg.drop_field_names),
        "artifacts": {k: (v.as_posix() if v is not None else None) for k, v in artifacts.items()},
        "models": {},
    }

    # 1) PTT-Full (Full PTG, d_F=128)
    if (
        "full" in requested_roles
        and artifacts["sparse_full_ckpt"] is not None
        and artifacts["sparse_full_ckpt"].is_file()
    ):
        full_e2e_cfg = make_cpu_e2e_cfg(cfg, int(cfg.teacher_hidden_dim))
        full_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(
            full_e2e_cfg, None, eval_only=True
        )
        model, ckpt_meta = load_ptt_family_sparse_model(
            e2e_cfg=full_e2e_cfg,
            dataset_obj=full_ds,
            num_classes=num_classes,
            ckpt_path=artifacts["sparse_full_ckpt"],
            device=torch.device("cpu"),
            fallback_hidden_dim=int(cfg.teacher_hidden_dim),
            sparse_mask_mode=str(cfg.sparse_mask_mode),
            sparse_dispatch_mode=str(cfg.sparse_dispatch_mode),
            renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
            always_keep_experts=cfg.always_keep_experts,
            collect_runtime_stats=bool(cfg.collect_bench_runtime_stats),
        )
        row, model_report = benchmark_case(
            cfg,
            "PTT-Full",
            model,
            full_ds,
            test_loader,
            num_classes,
            int(ckpt_meta["effective_hidden_dim"]),
            cfg.run_metrics_eval,
        )
        model_report["checkpoint"] = ckpt_meta
        rows.append(row)
        report["models"]["PTT-Full"] = model_report
        release_model(model)
        del full_ds, test_loader
        gc.collect()

    # 2) PTT-Distilled & 3) PTT-Lite (PTG-D)
    need_ptgd = (
        ("distilled" in requested_roles and artifacts["sparse_distilled_ckpt"] is not None and artifacts["sparse_distilled_ckpt"].is_file())
        or ("lite" in requested_roles and artifacts["sparse_lite_ckpt"] is not None and artifacts["sparse_lite_ckpt"].is_file())
    )
    if need_ptgd:
        if spec_path is None or not spec_path.is_file():
            raise FileNotFoundError(
                f"PTG-D specification JSON is required to benchmark Distilled/Lite under {cfg.run_dir}"
            )
        ptgd_e2e_cfg = make_cpu_e2e_cfg(cfg, int(cfg.student_hidden_dim))
        ptgd_ds, _, _, test_loader, num_classes = build_distilled_dataloaders(
            ptgd_e2e_cfg, str(spec_path), eval_only=True
        )
        for role, ckpt_key, display_name, fallback_dim in (
            ("distilled", "sparse_distilled_ckpt", "PTT-Distilled", int(cfg.student_hidden_dim)),
            ("lite", "sparse_lite_ckpt", "PTT-Lite", int(cfg.lite_d_lite)),
        ):
            ckpt_file = artifacts.get(ckpt_key)
            if role not in requested_roles or ckpt_file is None or not ckpt_file.is_file():
                continue
            model, ckpt_meta = load_ptt_family_sparse_model(
                e2e_cfg=ptgd_e2e_cfg,
                dataset_obj=ptgd_ds,
                num_classes=num_classes,
                ckpt_path=ckpt_file,
                device=torch.device("cpu"),
                fallback_hidden_dim=fallback_dim,
                sparse_mask_mode=str(cfg.sparse_mask_mode),
                sparse_dispatch_mode=str(cfg.sparse_dispatch_mode),
                renormalize_sparse_weights=bool(cfg.renormalize_sparse_weights),
                always_keep_experts=cfg.always_keep_experts,
                collect_runtime_stats=bool(cfg.collect_bench_runtime_stats),
            )
            row, model_report = benchmark_case(
                cfg,
                display_name,
                model,
                ptgd_ds,
                test_loader,
                num_classes,
                int(ckpt_meta["effective_hidden_dim"]),
                cfg.run_metrics_eval,
            )
            model_report["checkpoint"] = ckpt_meta
            rows.append(row)
            report["models"][display_name] = model_report
            release_model(model)
        del ptgd_ds, test_loader
        gc.collect()

    if not rows:
        return None

    summary_csv = out_dir / "cpu_sparse_e2e_summary.csv"
    report_json = out_dir / "cpu_sparse_e2e_report.json"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    report["outputs"] = {"summary_csv": summary_csv.as_posix(), "report_json": report_json.as_posix()}
    report_json.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified CPU macro-batch latency & throughput benchmark for PTT-Full, PTT-Distilled, and PTT-Lite."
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
        help="Subset of PTT models to benchmark (default: full distilled lite).",
    )
    parser.add_argument("--full-ckpt", type=Path, default=None)
    parser.add_argument("--distilled-ckpt", type=Path, default=None)
    parser.add_argument("--lite-ckpt", type=Path, default=None)
    parser.add_argument("--ptgd-spec", type=Path, default=None)
    parser.add_argument("--d-lite", type=int, default=None)
    parser.add_argument("--lambda-emb", type=float, default=None)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--bench-steps", type=int, default=None)
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--collect-bench-stats", action="store_true")
    parser.add_argument("--output-subdir", type=str, default="cpu_sparse_moe_benchmark")
    parser.add_argument("--no-require-audit", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    e2e_cfg, merged = resolve_inference_e2e_config(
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
        fallback_settings=USER_SETTINGS,
        num_workers=0,
    )

    cfg_settings = dict(USER_SETTINGS)
    cfg_settings.update(
        {
            "dataset_name": e2e_cfg.dataset_name,
            "root_path": e2e_cfg.root_path,
            "config_path": e2e_cfg.config_path,
            "vocab_path_override": e2e_cfg.vocab_path_override,
            "include_field_names": e2e_cfg.include_field_names,
            "include_label_names": e2e_cfg.include_label_names,
            "dataset_backend": e2e_cfg.dataset_backend,
            "model_ready_cache_path": e2e_cfg.model_ready_cache_path,
            "model_ready_cache_root": e2e_cfg.model_ready_cache_root,
            "model_ready_cache_policy": e2e_cfg.model_ready_cache_policy,
            "packet_selection_policy": e2e_cfg.packet_selection_policy,
            "data_quality_audit_path": e2e_cfg.data_quality_audit_path,
            "require_data_quality_audit": e2e_cfg.require_data_quality_audit,
            "ssl_mask_semantics": e2e_cfg.ssl_mask_semantics,
            "counter_mode": e2e_cfg.counter_mode,
            "numerical_mode": e2e_cfg.numerical_mode,
            "ptg_root_mode": e2e_cfg.ptg_root_mode,
            "sink_in_readout": e2e_cfg.sink_in_readout,
            "enforce_physical_only_batch": e2e_cfg.enforce_physical_only_batch,
            "ngi_salience_mode": e2e_cfg.ngi_salience_mode,
            "ngi_temperature": e2e_cfg.ngi_temperature,
            "flow_readout_mode": e2e_cfg.flow_readout_mode,
            "prune_unused_field_embedders": e2e_cfg.prune_unused_field_embedders,
            "enabled_layers": e2e_cfg.enabled_layers,
            "use_ip_address": e2e_cfg.use_ip_address,
            "use_mac_address": e2e_cfg.use_mac_address,
            "use_port": e2e_cfg.use_port,
            "drop_field_names": e2e_cfg.drop_field_names,
            "sink_name": e2e_cfg.sink_name,
            "teacher_hidden_dim": e2e_cfg.teacher_hidden_dim,
            "student_hidden_dim": e2e_cfg.student_hidden_dim,
            "lite_d_lite": args.d_lite if args.d_lite is not None else e2e_cfg.fixed_lite_d_lite,
            "lite_lambda_emb": args.lambda_emb if args.lambda_emb is not None else e2e_cfg.fixed_lite_lambda_emb,
            "num_heads": e2e_cfg.num_heads,
            "dropout_rate": e2e_cfg.dropout_rate,
            "flow_micro_packets_per_flow": e2e_cfg.flow_micro_packets_per_flow,
            "flow_macro_flows_per_batch": e2e_cfg.flow_macro_flows_per_batch,
            "sparse_mask_mode": merged.get("sparse_mask_mode", "presence_mask"),
            "sparse_dispatch_mode": merged.get("sparse_dispatch_mode", "grouped"),
            "renormalize_sparse_weights": merged.get("sparse_renormalize_weights", False),
            "always_keep_experts": merged.get("sparse_always_keep_experts", ["ip", "tcp_core"]),
            "run_dir": args.run_dir.as_posix(),
            "output_subdir": args.output_subdir,
            "collect_bench_runtime_stats": bool(args.collect_bench_stats),
            "run_metrics_eval": not bool(args.skip_metrics),
        }
    )
    if args.full_ckpt is not None:
        cfg_settings["sparse_full_ckpt_path"] = args.full_ckpt.as_posix()
    if args.distilled_ckpt is not None:
        cfg_settings["distilled_ckpt_path"] = args.distilled_ckpt.as_posix()
        cfg_settings["sparse_ckpt_path"] = args.distilled_ckpt.as_posix()
    if args.lite_ckpt is not None:
        cfg_settings["sparse_lite_ckpt_path"] = args.lite_ckpt.as_posix()
    if args.ptgd_spec is not None:
        cfg_settings["ptgd_spec_path"] = args.ptgd_spec.as_posix()
    if args.cpu_threads is not None:
        cfg_settings["cpu_num_threads"] = int(args.cpu_threads)
    if args.warmup_steps is not None:
        cfg_settings["warmup_steps"] = int(args.warmup_steps)
    if args.bench_steps is not None:
        cfg_settings["bench_steps"] = int(args.bench_steps)

    cfg = build_cfg(cfg_settings)
    configure_cpu_runtime(cfg)
    set_seed(int(cfg.seed), deterministic=False)

    run_dir = Path(cfg.run_dir)
    out_dir = run_dir / cfg.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    e2e_report = run_e2e_sparse_benchmark(cfg, out_dir, models_to_bench=args.models)
    if e2e_report is None:
        raise FileNotFoundError(
            f"No matching checkpoints found for requested models {args.models} under {run_dir}."
        )
    print(f"[CPU Sparse MoE] Wrote E2E summary: {e2e_report['outputs']['summary_csv']}")
    print(f"[CPU Sparse MoE] Wrote E2E report:  {e2e_report['outputs']['report_json']}")


if __name__ == "__main__":
    main()
