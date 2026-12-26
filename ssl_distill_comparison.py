from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import copy
import hashlib
import importlib.metadata
import gc
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.ProtocolTreeGAttention_le import (
    ClassBalancedFocalLoss,
    HierarchicalMoE,
    build_stabilized_adamw_groups,
    is_no_weight_decay_parameter,
    project_flow_readout_head,
    score_flow_readout_hidden_channels,
)
from utils.data_loader_ptga_le import (
    GNNTrafficDataset,
    build_node_roles_and_readout,
    compile_expert_ptg_hierarchy,
)
from utils.dataframe_tools import protocol_tree, add_root_layer
from utils.flow_batch_components import (
    FlowCentricBatchSampler,
    aggregate_logits_by_flow_tensor,
)
from utils.metrics import calculate_metrics, calculate_per_class_metrics
from utils.matrix_traffic_dataset import MatrixTrafficDataset
from utils.model_ready_cache import load_ready_manifest, resolve_ready_store
from utils.pyg_batch_utils import concat_ssl_views
from utils.ssl_augment import (
    apply_node_feature_mask,
    apply_sink_edge_dropout,
    build_sink_metadata,
)
from utils.stage_timing import StageACudaTimer, STAGE_B_TIMING_MARKS
from utils.training_statistics import DeviceWeightedMetrics


# TLS certificate fields are intentionally outside the PTT scope used by this
# project. Keep the names centralized so every runner removes them before PTG
# construction; merely leaving their values empty would still create a useless
# tls_x509 expert and alter graph topology/FLOPs.
TLS_X509_FIELD_NAMES: Tuple[str, ...] = (
    "tls.x509af.version",
    "tls.x509af.algorithm.id",
    "tls.x509if.oid",
    "tls.x509sat.printableString",
    "tls.x509af.notBefore",
    "tls.x509af.notAfter",
    "tls.x509ce.KeyUsage.digitalSignature",
    "tls.x509ce.KeyUsage.keyCertSign",
    "tls.x509ce.KeyUsage.cRLSign",
)

DEFAULT_DROP_FIELD_NAMES: Tuple[str, ...] = (
    "tls.handshake.extensions_server_name",
    *TLS_X509_FIELD_NAMES,
)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.detach().cpu().item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    return obj


def dataset_graph_signature(dataset: GNNTrafficDataset) -> Dict[str, Any]:
    """Return a stable PTG signature plus sink cardinality for preflight checks."""

    experts: Dict[str, Any] = {}
    for expert_name, graph in sorted(dataset.expert_graphs.items()):
        all_nodes = [str(node) for node in graph["all_nodes"]]
        edge_index = graph["edge_index"].detach().cpu()
        edges = sorted(
            (int(source), int(target))
            for source, target in zip(edge_index[0].tolist(), edge_index[1].tolist())
        )
        experts[str(expert_name)] = {
            "real_nodes": sorted(str(node) for node in graph["real_nodes"]),
            "all_nodes": all_nodes,
            "edges": edges,
            "sink_count": all_nodes.count(str(dataset.virtual_sink_name)),
        }
    encoded = json.dumps(experts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "experts": experts,
    }


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def release_memory(tag: str = "") -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tag:
        print(f"[mem] released: {tag}")


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def resolve_dynamic_flow_working_set(
    packets_per_flow: int,
    target_packets_per_device_batch: int,
    target_effective_flows_per_update: int,
    min_physical_flows_per_batch: int = 2,
) -> Dict[str, int]:
    """Resolve a K-aware physical batch and matching accumulation window."""
    k = int(packets_per_flow)
    packet_budget = int(target_packets_per_device_batch)
    effective_flows = int(target_effective_flows_per_update)
    minimum = int(min_physical_flows_per_batch)
    if min(k, packet_budget, effective_flows, minimum) < 1:
        raise ValueError("dynamic working-set inputs must be positive")
    physical_flows = max(minimum, packet_budget // k)
    physical_flows = min(physical_flows, effective_flows)
    accumulation_steps = (effective_flows + physical_flows - 1) // physical_flows
    return {
        "packets_per_flow": k,
        "target_packets_per_device_batch": packet_budget,
        "target_effective_flows_per_update": effective_flows,
        "physical_flows_per_batch": physical_flows,
        "physical_packets_per_batch": physical_flows * k,
        "gradient_accumulation_steps": accumulation_steps,
    }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def dataframe_label_distribution(df: pd.DataFrame) -> Dict[str, int]:
    if "label" not in df.columns:
        return {}
    counts = df["label"].fillna("<NA>").astype(str).value_counts(dropna=False)
    return {str(k): int(v) for k, v in counts.sort_index().items()}


def split_file_fingerprint(path: Path, df: pd.DataFrame) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path.resolve()), "exists": False}
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(x) for x in df.columns],
        "label_distribution": dataframe_label_distribution(df),
    }


def file_fingerprint(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    if not path.exists():
        return {"path": str(path.resolve()), "exists": False}
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path),
    }


def run_git_command(args: List[str]) -> Optional[bytes]:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None


def package_version(package_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_code_fingerprint(device: torch.device) -> Dict[str, Any]:
    commit_raw = run_git_command(["rev-parse", "HEAD"])
    status_raw = run_git_command(["status", "--porcelain", "--untracked-files=normal"])
    tracked_diff_raw = run_git_command(["diff", "--binary", "HEAD", "--"])
    cuda_device_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_device_name = torch.cuda.get_device_name(device)
    source_files = [
        Path(__file__).resolve(),
        (Path(__file__).resolve().parent / "utils" / "flow_batch_components.py").resolve(),
        (Path(__file__).resolve().parent / "models" / "ProtocolTreeGAttention_le.py").resolve(),
    ]
    return {
        "git_commit": commit_raw.decode("utf-8", errors="replace").strip() if commit_raw else None,
        "git_dirty": bool(status_raw.strip()) if status_raw is not None else None,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff_raw).hexdigest() if tracked_diff_raw is not None else None,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_geometric_version": package_version("torch-geometric"),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": str(device),
        "cuda_device_name": cuda_device_name,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "source_files": {
            str(path): file_fingerprint(path)
            for path in source_files
        },
    }


def build_checkpoint_payload(
    model: nn.Module,
    projector: Optional[nn.Module],
    checkpoint_metadata: Optional[Dict[str, Any]],
    epoch: Optional[int],
    best_val_f1_macro: Optional[float],
    checkpoint_kind: str,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "checkpoint_kind": str(checkpoint_kind),
        "epoch": int(epoch) if epoch is not None else None,
        "best_val_f1_macro": float(best_val_f1_macro) if best_val_f1_macro is not None else None,
    }
    if projector is not None:
        payload["projector_state_dict"] = projector.state_dict()
    if checkpoint_metadata:
        payload["experiment_metadata"] = checkpoint_metadata
    return payload


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def build_stage_a_training_checkpoint(
    *,
    model: nn.Module,
    projector: Optional[nn.Module],
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    checkpoint_metadata: Optional[Dict[str, Any]],
    epoch: int,
    history: Sequence[Mapping[str, Any]],
    completed_steps: int,
    checkpoint_kind: str,
    partial_batch_index: Optional[int] = None,
    guard_reason: Optional[str] = None,
) -> Dict[str, Any]:
    payload = build_checkpoint_payload(
        model=model,
        projector=projector,
        checkpoint_metadata=checkpoint_metadata,
        epoch=epoch,
        best_val_f1_macro=None,
        checkpoint_kind=checkpoint_kind,
    )
    payload.update(
        {
            "optimizer_state_dict": optimizer.state_dict(),
            "grad_scaler_state_dict": scaler.state_dict(),
            "history": [dict(row) for row in history],
            "completed_steps": int(completed_steps),
            "rng_state": capture_rng_state(),
            "partial_batch_index": (
                int(partial_batch_index) if partial_batch_index is not None else None
            ),
            "guard_reason": guard_reason,
        }
    )
    return payload


def stage_a_memory_guard_reason(
    *,
    reserved_bytes: int,
    total_bytes: int,
    batch_seconds: float,
    previous_batch_seconds: Sequence[float],
    reserved_limit_ratio: float,
    batch_stall_factor: float,
    minimum_stall_seconds: float,
    allocated_bytes: int = 0,
    allocated_limit_ratio: float = 1.0,
    completed_steps: int = 0,
    growth_warmup_steps: int = 128,
    growth_window_steps: int = 256,
    allocated_history: Optional[Sequence[int]] = None,
    reserved_history: Optional[Sequence[int]] = None,
    max_allocated_growth_bytes: int = 256 * 1024 * 1024,
    max_reserved_growth_bytes: int = 1024 * 1024 * 1024,
) -> Optional[str]:
    if total_bytes > 0 and allocated_bytes / total_bytes >= allocated_limit_ratio:
        return (
            "CUDA allocated-memory guard triggered: "
            f"{allocated_bytes}/{total_bytes} bytes "
            f"({allocated_bytes / total_bytes:.3%}) >= {allocated_limit_ratio:.3%}"
        )
    if total_bytes > 0 and reserved_bytes / total_bytes >= reserved_limit_ratio:
        return (
            "CUDA reserved-memory guard triggered: "
            f"{reserved_bytes}/{total_bytes} bytes "
            f"({reserved_bytes / total_bytes:.3%}) >= {reserved_limit_ratio:.3%}"
        )
    window = int(growth_window_steps)
    if int(completed_steps) >= int(growth_warmup_steps) and window > 0:
        for label, history, current, limit in (
            ("allocated", allocated_history, allocated_bytes, max_allocated_growth_bytes),
            ("reserved", reserved_history, reserved_bytes, max_reserved_growth_bytes),
        ):
            samples = [int(value) for value in (history or ())] + [int(current)]
            if len(samples) >= 2 * window:
                previous_floor = min(samples[-2 * window : -window])
                current_floor = min(samples[-window:])
                growth = current_floor - previous_floor
                if growth > int(limit):
                    return (
                        f"CUDA {label}-memory growth guard triggered: "
                        f"rolling floor grew by {growth} bytes > {int(limit)} bytes "
                        f"across {window}-step windows"
                    )
    if previous_batch_seconds:
        median_seconds = float(np.median(np.asarray(previous_batch_seconds, dtype=np.float64)))
        stall_limit = max(float(minimum_stall_seconds), median_seconds * batch_stall_factor)
        if batch_seconds >= stall_limit:
            return (
                "Stage A batch-stall guard triggered: "
                f"{batch_seconds:.3f}s >= {stall_limit:.3f}s "
                f"(median={median_seconds:.3f}s, factor={batch_stall_factor:.3f})"
            )
    return None


def write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Replace a small JSON status file without exposing partial contents."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(to_jsonable(dict(payload)), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def move_batch_to_device(batch_dict: Dict, device: torch.device) -> Dict:
    for key, value in batch_dict.items():
        if hasattr(value, "to"):
            try:
                batch_dict[key] = value.to(device, non_blocking=True)
            except TypeError:
                batch_dict[key] = value.to(device)
    return batch_dict


def maybe_drop_fields_from_batch(batch_dict: Dict, drop_field_names: Optional[List[str]] = None) -> Dict:
    if not drop_field_names:
        return batch_dict
    names = [str(x) for x in drop_field_names if str(x).strip()]
    if not names:
        return batch_dict
    for _, value in batch_dict.items():
        if not hasattr(value, "__dict__"):
            continue
        for field_name in names:
            if hasattr(value, field_name):
                try:
                    delattr(value, field_name)
                except AttributeError:
                    pass
    return batch_dict


def drop_configured_fields_from_dataframe(
    df: pd.DataFrame,
    drop_field_names: Optional[Tuple[str, ...]],
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop blocked fields before dataset/PTG graph construction, not only at batch time."""
    if df is None or df.empty or not drop_field_names:
        return df, []
    protected = {"label", "label_id", "flow_id"}
    requested = [str(x).strip() for x in drop_field_names if str(x).strip()]
    drop_cols = [c for c in requested if c in df.columns and c not in protected]
    if not drop_cols:
        return df, []
    return df.drop(columns=drop_cols), drop_cols


def get_primary_expert_key(batch_dict: Dict[str, Any]) -> str:
    for k, v in batch_dict.items():
        if hasattr(v, "y"):
            return k
    raise RuntimeError("No expert Data object with label 'y' found in batch.")


def build_label_mapping(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, int]:
    all_labels = set()
    for d in (train_df, val_df, test_df):
        if "label" in d.columns:
            all_labels.update(d["label"].astype(str).tolist())
    labels_sorted = sorted(all_labels)
    return {name: i for i, name in enumerate(labels_sorted)}


def ensure_label_columns(df: pd.DataFrame, label_to_id: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "label" not in out.columns:
        out["label"] = "ssl"
    out["label"] = out["label"].astype(str)
    out["label_id"] = out["label"].map(label_to_id).fillna(0).astype(int)
    return out


def _create_edge_index_from_tree(ptree: Dict[str, List[str]], field_to_node_idx: Dict[str, int]) -> torch.Tensor:
    edge_list = []
    for parent, children in ptree.items():
        if parent not in field_to_node_idx:
            continue
        parent_idx = field_to_node_idx[parent]
        for child in children:
            if child not in field_to_node_idx:
                continue
            child_idx = field_to_node_idx[child]
            edge_list.append([child_idx, parent_idx])
            edge_list.append([parent_idx, child_idx])
    if not edge_list:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edge_list, dtype=torch.long).t().contiguous()


def _augment_edge_index_with_virtual_sink(
    edge_index: torch.Tensor,
    field_to_node_idx: Dict[str, int],
    all_nodes: List[str],
    sink_name: str,
) -> torch.Tensor:
    sink_idx = field_to_node_idx.get(sink_name)
    if sink_idx is None:
        return edge_index

    sink_edges: List[List[int]] = []
    for n in all_nodes:
        if n == sink_name:
            continue
        ni = field_to_node_idx.get(n)
        if ni is None:
            continue
        sink_edges.append([sink_idx, ni])
        sink_edges.append([ni, sink_idx])

    if not sink_edges:
        return edge_index
    sink_edge_index = torch.tensor(sink_edges, dtype=torch.long).t().contiguous()
    if edge_index.numel() == 0:
        return sink_edge_index
    return torch.cat([edge_index, sink_edge_index], dim=1).contiguous()


def build_full_expert_graphs_for_flops(dataset: GNNTrafficDataset) -> Dict[str, Dict]:
    graphs: Dict[str, Dict] = {}
    ptg_root_mode = str(getattr(dataset, "ptg_root_mode", "legacy_global_root"))
    sink_in_readout = bool(getattr(dataset, "sink_in_readout", True))
    enforce_phys = bool(getattr(dataset, "enforce_physical_only_batch", False))
    for name, expert_fields in dataset.expert_definitions.items():
        real_nodes_for_expert = sorted(list(expert_fields.intersection(dataset.physical_fields)))
        if not real_nodes_for_expert:
            continue

        ptree = compile_expert_ptg_hierarchy(
            real_nodes_for_expert,
            backbone_mode=dataset.backbone_mode,
            ptg_root_mode=ptg_root_mode,
        )

        ptree_nodes = set(ptree.keys())
        for children in ptree.values():
            ptree_nodes.update(children)
        ptree_nodes.update(real_nodes_for_expert)
        ptree_nodes.discard("statistics")
        if dataset.enable_virtual_sink:
            ptree_nodes.add(dataset.virtual_sink_name)

        all_nodes_for_expert = sorted(list(ptree_nodes))
        field_to_node_idx = {n: i for i, n in enumerate(all_nodes_for_expert)}
        edge_index = _create_edge_index_from_tree(ptree, field_to_node_idx)
        if dataset.enable_virtual_sink:
            edge_index = _augment_edge_index_with_virtual_sink(
                edge_index=edge_index,
                field_to_node_idx=field_to_node_idx,
                all_nodes=all_nodes_for_expert,
                sink_name=dataset.virtual_sink_name,
            )
        node_roles, readout_indices = build_node_roles_and_readout(
            all_nodes_for_expert,
            real_nodes_for_expert,
            virtual_sink_name=dataset.virtual_sink_name,
            sink_in_readout=sink_in_readout,
        )

        graphs[name] = {
            "real_nodes": real_nodes_for_expert,
            "all_nodes": all_nodes_for_expert,
            "field_to_node_idx": field_to_node_idx,
            "edge_index": edge_index,
            "node_roles": node_roles,
            "readout_node_indices": readout_indices,
            "enforce_node_roles": enforce_phys,
        }
    return graphs


def estimate_hierarchical_moe_flops(
    expert_graphs: Dict[str, Dict],
    hidden_dim: int,
    num_heads: int,
    packets_per_batch: int,
    train_multiplier: float = 3.0,
) -> Dict[str, Any]:
    f = int(hidden_dim)
    h = int(num_heads)
    total_forward_per_packet = 0
    total_nodes = 0
    total_edges = 0
    detail = {}

    for name, graph in expert_graphs.items():
        n = int(len(graph["all_nodes"]))
        e = int(graph["edge_index"].shape[1])

        proj1 = n * f * (h * f)
        attn1 = e * h * (2 * f)
        agg1 = e * h * f

        proj2 = n * (h * f) * f
        attn2 = e * (2 * f)
        agg2 = e * f

        expert_forward = int(proj1 + attn1 + agg1 + proj2 + attn2 + agg2)
        detail[name] = {
            "nodes": n,
            "edges": e,
            "forward_flops_per_packet": expert_forward,
        }
        total_forward_per_packet += expert_forward
        total_nodes += n
        total_edges += e

    packets_per_batch = max(1, int(packets_per_batch))
    forward_per_batch = int(total_forward_per_packet * packets_per_batch)
    train_per_batch = int(float(forward_per_batch) * float(train_multiplier))

    return {
        "hidden_dim": f,
        "num_heads": h,
        "packets_per_batch_assumed": packets_per_batch,
        "train_multiplier_assumed": float(train_multiplier),
        "total_nodes": int(total_nodes),
        "total_edges": int(total_edges),
        "forward_flops_per_packet": int(total_forward_per_packet),
        "forward_flops_per_batch": int(forward_per_batch),
        "train_flops_per_batch": int(train_per_batch),
        "experts": detail,
    }


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }


def _topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return torch.empty((0,), dtype=torch.long)
    k = min(int(k), int(scores.numel()))
    _, idx = torch.topk(scores.detach().cpu(), k=k, largest=True, sorted=True)
    return idx.to(dtype=torch.long)


def _expanded_head_indices(hidden_idx: torch.Tensor, hidden_dim: int, heads: int) -> torch.Tensor:
    return torch.cat([hidden_idx + int(h) * int(hidden_dim) for h in range(int(heads))], dim=0).to(dtype=torch.long)


_GAT_LINEAR_ATTRS = ("lin", "lin_src", "lin_dst", "lin_l", "lin_r")


def _iter_unique_gat_linears(conv: nn.Module) -> List[Tuple[str, nn.Module]]:
    seen = set()
    out: List[Tuple[str, nn.Module]] = []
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
    direct = getattr(src_conv, dst_attr, None)
    if direct is not None and hasattr(direct, "weight"):
        return direct
    candidates = _iter_unique_gat_linears(src_conv)
    if len(candidates) == 1:
        return candidates[0][1]
    for fallback in _GAT_LINEAR_ATTRS:
        module = getattr(src_conv, fallback, None)
        if module is not None and hasattr(module, "weight"):
            return module
    raise AttributeError(f"Could not find compatible GAT linear for attr={dst_attr}.")


def _iter_gat_attention_tensors(conv: nn.Module, kind: str) -> List[Tuple[str, torch.Tensor]]:
    attrs = ("att_src", "att_l") if kind == "src" else ("att_dst", "att_r")
    return [(attr, getattr(conv, attr)) for attr in attrs if getattr(conv, attr, None) is not None]


def _get_compatible_gat_attention(src_conv: nn.Module, dst_attr: str, kind: str) -> torch.Tensor:
    direct = getattr(src_conv, dst_attr, None)
    if direct is not None:
        return direct
    candidates = dict(_iter_gat_attention_tensors(src_conv, kind))
    for fallback in (("att_src", "att_l") if kind == "src" else ("att_dst", "att_r")):
        tensor = candidates.get(fallback)
        if tensor is not None:
            return tensor
    raise AttributeError(f"Could not find compatible GAT {kind} attention for attr={dst_attr}.")


def _copy_projected_gat_attention(dst_conv: nn.Module, src_conv: nn.Module, hidden_idx: torch.Tensor, kind: str) -> int:
    copied = 0
    for attr, dst_tensor in _iter_gat_attention_tensors(dst_conv, kind):
        src_tensor = _get_compatible_gat_attention(src_conv, attr, kind)
        dst_tensor.copy_(src_tensor[:, :, hidden_idx])
        copied += 1
    return copied


def _copy_projected_gat_linears(
    dst_conv: nn.Module,
    src_conv: nn.Module,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
) -> int:
    copied = 0
    for attr, dst_linear in _iter_unique_gat_linears(dst_conv):
        src_linear = _get_compatible_gat_linear(src_conv, attr)
        dst_linear.weight.copy_(src_linear.weight[row_idx][:, col_idx])
        copied += 1
    return copied


def compute_hidden_channel_scores_for_projection(model: HierarchicalMoE) -> torch.Tensor:
    d = int(model.hidden_dim)
    scores = torch.zeros(d, dtype=torch.float64)
    for expert in model.experts.values():
        scores += expert.abstract_node_embeddings.weight.detach().float().cpu().pow(2).sum(dim=0).double()
        scores += expert.align_norm.weight.detach().float().cpu().pow(2).double()
        for aligner in expert.aligners.values():
            scores += aligner.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        conv1 = expert.conv1
        heads = int(conv1.heads)
        for _, linear in _iter_unique_gat_linears(conv1):
            w = linear.weight.detach().float().cpu()
            scores += w.pow(2).sum(dim=0).double()
            if w.numel() == heads * d * d:
                scores += w.view(heads, d, d).pow(2).sum(dim=(0, 2)).double()
        for _, att in _iter_gat_attention_tensors(conv1, "src") + _iter_gat_attention_tensors(conv1, "dst"):
            scores += att.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
        conv2 = expert.conv2
        for _, linear in _iter_unique_gat_linears(conv2):
            w = linear.weight.detach().float().cpu()
            scores += w.pow(2).sum(dim=1).double()
            if w.numel() == d * heads * d:
                scores += w.view(d, heads, d).pow(2).sum(dim=(0, 1)).double()
        for _, att in _iter_gat_attention_tensors(conv2, "src") + _iter_gat_attention_tensors(conv2, "dst"):
            scores += att.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
    if getattr(model, "flow_readout_head", None) is not None:
        scores += score_flow_readout_hidden_channels(model.flow_readout_head)
    elif getattr(model, "aggregator", None) is not None:
        scores += model.aggregator[0].weight.detach().float().cpu().pow(2).double()
        scores += model.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=0).double()
    return scores


def _copy_exact_shape_parameters(dst: nn.Module, src: nn.Module) -> int:
    dst_state = dst.state_dict()
    src_state = src.state_dict()
    copied = 0
    for name, dst_value in dst_state.items():
        src_value = src_state.get(name)
        if src_value is not None and tuple(src_value.shape) == tuple(dst_value.shape):
            dst_value.copy_(src_value.detach().to(device=dst_value.device, dtype=dst_value.dtype))
            copied += 1
    dst.load_state_dict(dst_state, strict=True)
    return copied


def initialize_distilled_from_full_channel_projection(
    student: HierarchicalMoE,
    full_teacher: HierarchicalMoE,
) -> Dict[str, Any]:
    d_teacher = int(full_teacher.hidden_dim)
    d_student = int(student.hidden_dim)
    if d_student > d_teacher:
        raise ValueError(f"Student hidden dim {d_student} cannot exceed full teacher hidden dim {d_teacher}.")
    common_experts = sorted(set(student.gnn_expert_names).intersection(full_teacher.gnn_expert_names))
    if not common_experts:
        raise ValueError("No common experts between full teacher and distilled student.")

    hidden_scores = compute_hidden_channel_scores_for_projection(full_teacher)
    hidden_idx = _topk_indices(hidden_scores, d_student)
    device = next(full_teacher.parameters()).device
    hidden_idx_device = hidden_idx.to(device)
    teacher_heads = int(next(iter(full_teacher.experts.values())).conv1.heads)
    student_heads = int(next(iter(student.experts.values())).conv1.heads)
    if teacher_heads != student_heads:
        raise ValueError("Full teacher and distilled student must use the same GAT head count.")
    teacher_head_idx_device = _expanded_head_indices(hidden_idx, d_teacher, teacher_heads).to(device)

    meta: Dict[str, Any] = {
        "method": "full_channel_projection_v1",
        "teacher_hidden_dim": d_teacher,
        "student_hidden_dim": d_student,
        "selected_hidden_channels": [int(x) for x in hidden_idx.tolist()],
        "hidden_channel_scores": [float(x) for x in hidden_scores.tolist()],
        "common_experts": common_experts,
        "expert_node_matches": {},
        "copied_exact_shape_params": 0,
        "copied_gat_linear_modules": 0,
        "copied_gat_attention_tensors": 0,
    }

    with torch.no_grad():
        meta["copied_exact_shape_params"] = int(_copy_exact_shape_parameters(student, full_teacher))
        for name in common_experts:
            s_exp = student.experts[name]
            t_exp = full_teacher.experts[name]
            t_node_to_idx = {str(node): idx for idx, node in enumerate(t_exp.node_fields)}
            matched_nodes: List[str] = []
            unmatched_nodes: List[str] = []
            for s_idx, node_name in enumerate(s_exp.node_fields):
                t_idx = t_node_to_idx.get(str(node_name))
                if t_idx is None:
                    unmatched_nodes.append(str(node_name))
                    continue
                s_exp.abstract_node_embeddings.weight[s_idx].copy_(t_exp.abstract_node_embeddings.weight[t_idx, hidden_idx_device])
                if s_idx < s_exp.feature_mask_logits.numel() and t_idx < t_exp.feature_mask_logits.numel():
                    s_exp.feature_mask_logits[s_idx].copy_(t_exp.feature_mask_logits[t_idx])
                matched_nodes.append(str(node_name))

            s_exp.align_norm.weight.copy_(t_exp.align_norm.weight[hidden_idx_device])
            s_exp.align_norm.bias.copy_(t_exp.align_norm.bias[hidden_idx_device])
            for aligner_name, s_aligner in s_exp.aligners.items():
                if aligner_name not in t_exp.aligners:
                    continue
                t_aligner = t_exp.aligners[aligner_name]
                s_aligner.weight.copy_(t_aligner.weight[hidden_idx_device, :])
                s_aligner.bias.copy_(t_aligner.bias[hidden_idx_device])

            meta["copied_gat_attention_tensors"] += int(_copy_projected_gat_attention(s_exp.conv1, t_exp.conv1, hidden_idx_device, "src"))
            meta["copied_gat_attention_tensors"] += int(_copy_projected_gat_attention(s_exp.conv1, t_exp.conv1, hidden_idx_device, "dst"))
            if getattr(s_exp.conv1, "bias", None) is not None:
                s_exp.conv1.bias.copy_(t_exp.conv1.bias[teacher_head_idx_device])
            meta["copied_gat_linear_modules"] += int(_copy_projected_gat_linears(
                s_exp.conv1, t_exp.conv1, row_idx=teacher_head_idx_device, col_idx=hidden_idx_device
            ))

            meta["copied_gat_attention_tensors"] += int(_copy_projected_gat_attention(s_exp.conv2, t_exp.conv2, hidden_idx_device, "src"))
            meta["copied_gat_attention_tensors"] += int(_copy_projected_gat_attention(s_exp.conv2, t_exp.conv2, hidden_idx_device, "dst"))
            if getattr(s_exp.conv2, "bias", None) is not None:
                s_exp.conv2.bias.copy_(t_exp.conv2.bias[hidden_idx_device])
            meta["copied_gat_linear_modules"] += int(_copy_projected_gat_linears(
                s_exp.conv2, t_exp.conv2, row_idx=hidden_idx_device, col_idx=teacher_head_idx_device
            ))

            meta["expert_node_matches"][name] = {
                "matched": len(matched_nodes),
                "unmatched": len(unmatched_nodes),
                "matched_nodes": matched_nodes,
                "unmatched_nodes": unmatched_nodes,
            }

        if int(student.num_total_experts) == int(full_teacher.num_total_experts):
            gate_hidden_idx = _topk_indices(
                full_teacher.gating_network[0].weight.detach().float().cpu().pow(2).sum(dim=1)
                + full_teacher.gating_network[2].weight.detach().float().cpu().pow(2).sum(dim=0),
                int(student.gating_network[0].out_features),
            )
            gate_input_idx = torch.cat([hidden_idx + path_idx * d_teacher for path_idx in range(int(student.num_total_experts))])
            gate_hidden_idx_device = gate_hidden_idx.to(device)
            gate_input_idx_device = gate_input_idx.to(device)
            student.gating_network[0].weight.copy_(full_teacher.gating_network[0].weight[gate_hidden_idx_device][:, gate_input_idx_device])
            student.gating_network[0].bias.copy_(full_teacher.gating_network[0].bias[gate_hidden_idx_device])
            student.gating_network[2].weight.copy_(full_teacher.gating_network[2].weight[:, gate_hidden_idx_device])
            student.gating_network[2].bias.copy_(full_teacher.gating_network[2].bias)
            meta["selected_gate_hidden_channels"] = [int(x) for x in gate_hidden_idx.tolist()]
        else:
            meta["gating_projection_skipped"] = "teacher/student expert count mismatch"

        if getattr(student, "flow_readout_head", None) is not None and getattr(full_teacher, "flow_readout_head", None) is not None:
            meta["selected_flow_pool_channels"] = project_flow_readout_head(
                student.flow_readout_head,
                full_teacher.flow_readout_head,
                hidden_idx,
            )
        elif getattr(student, "aggregator", None) is not None and getattr(full_teacher, "aggregator", None) is not None:
            agg_hidden_idx = _topk_indices(
                full_teacher.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=1)
                + full_teacher.aggregator[4].weight.detach().float().cpu().pow(2).sum(dim=0),
                int(student.aggregator[1].out_features),
            )
            agg_hidden_idx_device = agg_hidden_idx.to(device)
            student.aggregator[0].weight.copy_(full_teacher.aggregator[0].weight[hidden_idx_device])
            student.aggregator[0].bias.copy_(full_teacher.aggregator[0].bias[hidden_idx_device])
            student.aggregator[1].weight.copy_(full_teacher.aggregator[1].weight[agg_hidden_idx_device][:, hidden_idx_device])
            student.aggregator[1].bias.copy_(full_teacher.aggregator[1].bias[agg_hidden_idx_device])
            student.aggregator[4].weight.copy_(full_teacher.aggregator[4].weight[:, agg_hidden_idx_device])
            student.aggregator[4].bias.copy_(full_teacher.aggregator[4].bias)
            meta["selected_aggregator_hidden_channels"] = [int(x) for x in agg_hidden_idx.tolist()]

    return meta


def build_full_teacher_for_projection(
    cfg: "RunConfig",
    train_dataset: GNNTrafficDataset,
    vocab_path: Path,
    num_classes: int,
    device: torch.device,
    ckpt_path: Path,
) -> HierarchicalMoE:
    teacher = HierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=str(vocab_path),
        num_classes=num_classes,
        expert_graph_info=build_full_expert_graphs_for_flops(train_dataset),
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=cfg.teacher_hidden_dim,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        numerical_mode=cfg.numerical_mode,
        ngi_salience_mode=cfg.ngi_salience_mode,
        ngi_temperature=cfg.ngi_temperature,
        flow_readout_mode=cfg.flow_readout_mode,
        max_packets_per_flow=cfg.flow_micro_packets_per_flow,
        prune_unused_field_embedders=bool(getattr(cfg, "prune_unused_field_embedders", False)),
    ).to(device)
    obj = torch.load(ckpt_path, map_location=device)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    target_keys = set(teacher.state_dict().keys())
    filtered_state = {
        k: v
        for k, v in state.items()
        if (k in target_keys or ".embedding_layers." not in k)
    }
    teacher.load_state_dict(filtered_state, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def set_requires_grad(module: Optional[nn.Module], requires_grad: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = requires_grad


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor contents independently of ``torch.save`` serialization."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(str(name).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parameter_group_name(parameter_name: str) -> str:
    """Map model parameter names to stable diagnostic groups."""

    parts = str(parameter_name).split(".")
    if len(parts) >= 2 and parts[0] == "experts":
        return str(parts[1])
    if parts[0] == "shared_field_embedder":
        return "shared_embedding"
    if parts[0] == "gating_network":
        return "moe_gating"
    if parts[0] in {"aggregator", "flow_readout_head"}:
        return "classifier"
    if parts[0] in {"flow_stats_embedder", "flow_output_norm"}:
        return "flow_features"
    return str(parts[0])


def clone_named_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        str(name): parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }


def relative_parameter_drift(
    model: nn.Module,
    reference: Mapping[str, torch.Tensor],
) -> Dict[str, Dict[str, float]]:
    """Return per-module relative L2 parameter drift from a reference state."""

    accum: Dict[str, Dict[str, float]] = {}
    for name, parameter in model.named_parameters():
        if name not in reference:
            raise ValueError(f"parameter drift reference is missing {name!r}")
        current = parameter.detach().cpu().to(dtype=torch.float64)
        baseline = reference[name].detach().cpu().to(dtype=torch.float64)
        if current.shape != baseline.shape:
            raise ValueError(f"parameter drift shape mismatch for {name!r}")
        group = parameter_group_name(name)
        stats = accum.setdefault(
            group,
            {"delta_sq": 0.0, "reference_sq": 0.0, "parameter_count": 0.0},
        )
        stats["delta_sq"] += float(torch.sum((current - baseline) ** 2).item())
        stats["reference_sq"] += float(torch.sum(baseline**2).item())
        stats["parameter_count"] += float(parameter.numel())
    return {
        group: {
            "relative_l2": float(
                stats["delta_sq"] ** 0.5 / max(stats["reference_sq"] ** 0.5, 1e-12)
            ),
            "delta_l2": float(stats["delta_sq"] ** 0.5),
            "reference_l2": float(stats["reference_sq"] ** 0.5),
            "parameter_count": int(stats["parameter_count"]),
        }
        for group, stats in sorted(accum.items())
    }


def gradient_norms_by_group(model: nn.Module) -> Dict[str, float]:
    squared: Dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        group = parameter_group_name(name)
        grad = parameter.grad.detach().to(dtype=torch.float64)
        squared[group] = squared.get(group, 0.0) + float(torch.sum(grad**2).item())
    return {group: float(value**0.5) for group, value in sorted(squared.items())}


def objective_gradient_interactions(
    model: nn.Module,
    weighted_objectives: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    """Measure weighted objective gradient norms/cosines without populating ``.grad``."""

    named_parameters = [
        (str(name), parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        return {}
    parameter_names = [name for name, _ in named_parameters]
    parameters = [parameter for _, parameter in named_parameters]
    gradients: Dict[str, Tuple[Optional[torch.Tensor], ...]] = {}
    for objective_name, objective in weighted_objectives.items():
        if not objective.requires_grad:
            continue
        gradients[str(objective_name)] = torch.autograd.grad(
            objective,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )

    group_names = sorted({parameter_group_name(name) for name in parameter_names})
    groups = ["all", *group_names]
    squared: Dict[Tuple[str, str], float] = {}
    for objective_name, objective_gradients in gradients.items():
        for parameter_name, gradient in zip(parameter_names, objective_gradients):
            if gradient is None:
                continue
            value = float(torch.sum(gradient.detach().to(dtype=torch.float64) ** 2).item())
            parameter_group = parameter_group_name(parameter_name)
            squared[(objective_name, parameter_group)] = (
                squared.get((objective_name, parameter_group), 0.0) + value
            )
            squared[(objective_name, "all")] = squared.get((objective_name, "all"), 0.0) + value

    metrics: Dict[str, float] = {}
    objective_names = sorted(gradients)
    for objective_name in objective_names:
        for group in groups:
            norm = squared.get((objective_name, group), 0.0) ** 0.5
            metrics[f"gradient_norm::{objective_name}::{group}"] = float(norm)

    for left_index, left_name in enumerate(objective_names):
        for right_name in objective_names[left_index + 1 :]:
            dots = {group: 0.0 for group in groups}
            for parameter_name, left_gradient, right_gradient in zip(
                parameter_names,
                gradients[left_name],
                gradients[right_name],
            ):
                if left_gradient is None or right_gradient is None:
                    continue
                dot = float(
                    torch.sum(
                        left_gradient.detach().to(dtype=torch.float64)
                        * right_gradient.detach().to(dtype=torch.float64)
                    ).item()
                )
                parameter_group = parameter_group_name(parameter_name)
                dots[parameter_group] += dot
                dots["all"] += dot
            for group in groups:
                denominator = (
                    squared.get((left_name, group), 0.0) ** 0.5
                    * squared.get((right_name, group), 0.0) ** 0.5
                )
                metrics[
                    f"gradient_cosine::{left_name}::{right_name}::{group}"
                ] = float(dots[group] / denominator) if denominator > 0.0 else 0.0

    if "instance" in gradients:
        for objective_name in objective_names:
            if objective_name == "instance":
                continue
            for group in groups:
                instance_norm = squared.get(("instance", group), 0.0) ** 0.5
                objective_norm = squared.get((objective_name, group), 0.0) ** 0.5
                metrics[
                    f"gradient_norm_ratio::{objective_name}::instance::{group}"
                ] = float(objective_norm / instance_norm) if instance_norm > 0.0 else 0.0
    return metrics


def trainable_parameter_counts_by_group(model: nn.Module) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = parameter_group_name(name)
            counts[group] = counts.get(group, 0) + int(parameter.numel())
    return dict(sorted(counts.items()))


STAGE_B_EXPERT_GROUPS: Tuple[str, ...] = (
    "ip",
    "tcp_core",
    "tcp_options",
    "tls_record",
    "tls_handshake",
)
STAGE_B_OPTIMIZER_GROUPS: Tuple[str, ...] = (
    "classifier",
    "moe_gating",
    "experts",
    "shared_embedding",
)


def validate_stage_b_finetune_config(
    *,
    epochs: int,
    head_gate_warmup_epochs: int,
    gate_lr_multiplier: float,
    expert_lr_multiplier: float,
    shared_embedding_lr_multiplier: float,
    l2_sp_weight: float,
    shared_l2_sp_weight: float,
    l2_sp_groups: Sequence[str],
    route_anchor_weight: float,
    route_anchor_tolerance: float,
    record_group_drift_every_n_epochs: int,
) -> Tuple[str, ...]:
    """Validate P1 fine-tuning settings and return a normalized L2-SP scope."""

    if int(epochs) < 1:
        raise ValueError("Stage B epochs must be at least 1")
    if not 0 <= int(head_gate_warmup_epochs) < int(epochs):
        raise ValueError(
            "stage_b_head_gate_warmup_epochs must satisfy "
            "0 <= warmup < stage_b_epochs"
        )
    for name, value in (
        ("stage_b_gate_lr_multiplier", gate_lr_multiplier),
        ("stage_b_expert_lr_multiplier", expert_lr_multiplier),
        ("stage_b_shared_embedding_lr_multiplier", shared_embedding_lr_multiplier),
    ):
        if not np.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be finite and within [0, 1]")
    if not np.isfinite(float(l2_sp_weight)) or float(l2_sp_weight) < 0.0:
        raise ValueError("stage_b_l2_sp_weight must be finite and non-negative")
    if not np.isfinite(float(shared_l2_sp_weight)) or float(shared_l2_sp_weight) < 0.0:
        raise ValueError(
            "stage_b_shared_l2_sp_weight must be finite and non-negative"
        )
    if not np.isfinite(float(route_anchor_weight)) or float(route_anchor_weight) < 0.0:
        raise ValueError(
            "stage_b_route_anchor_weight must be finite and non-negative"
        )
    if (
        not np.isfinite(float(route_anchor_tolerance))
        or not 0.0 <= float(route_anchor_tolerance) <= 1.0
    ):
        raise ValueError(
            "stage_b_route_anchor_tolerance must be finite and within [0, 1]"
        )
    if int(record_group_drift_every_n_epochs) < 0:
        raise ValueError(
            "stage_b_record_group_drift_every_n_epochs must be non-negative"
        )
    normalized = tuple(str(group).strip() for group in l2_sp_groups)
    if not normalized or any(not group for group in normalized):
        raise ValueError("stage_b_l2_sp_groups must be non-empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("stage_b_l2_sp_groups must not contain duplicates")
    invalid = sorted(set(normalized).difference(STAGE_B_EXPERT_GROUPS))
    if invalid:
        raise ValueError(
            "stage_b_l2_sp_groups contains unsupported groups: " + ", ".join(invalid)
        )
    return normalized


def stage_b_optimizer_group_name(parameter_name: str) -> str:
    """Map a model parameter to one and only one P1 optimizer group."""

    diagnostic_group = parameter_group_name(parameter_name)
    if diagnostic_group in STAGE_B_EXPERT_GROUPS:
        return "experts"
    if diagnostic_group in {"classifier", "moe_gating", "shared_embedding"}:
        return diagnostic_group
    raise ValueError(
        f"Stage B parameter {parameter_name!r} maps to unsupported group "
        f"{diagnostic_group!r}"
    )


def build_adamw(
    params: Any,
    *,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    implementation: str = "adamw",
    device: Optional[torch.device] = None,
) -> optim.AdamW:
    """Build an explicit AdamW implementation without silent fallback."""

    implementation = str(implementation).strip().lower()
    if implementation not in {"adamw", "adamw_fused"}:
        raise ValueError(
            "optimizer implementation must be 'adamw' or 'adamw_fused'"
        )
    kwargs: Dict[str, Any] = {}
    if lr is not None:
        kwargs["lr"] = float(lr)
    if weight_decay is not None:
        kwargs["weight_decay"] = float(weight_decay)
    if implementation == "adamw_fused":
        if device is None or torch.device(device).type != "cuda":
            raise ValueError("adamw_fused requires an explicit CUDA device")
        kwargs["fused"] = True
    try:
        return optim.AdamW(params, **kwargs)
    except (TypeError, RuntimeError) as exc:
        if implementation == "adamw_fused":
            raise RuntimeError(
                "adamw_fused is unavailable in the current PyTorch/CUDA runtime"
            ) from exc
        raise


def build_stage_b_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    gate_lr_multiplier: float = 1.0,
    expert_lr_multiplier: float = 1.0,
    shared_embedding_lr_multiplier: float = 1.0,
    projector: Optional[nn.Module] = None,
    optimizer_impl: str = "adamw",
    device: Optional[torch.device] = None,
    no_decay_gates: bool = False,
) -> Tuple[optim.AdamW, Dict[str, Dict[str, Any]], Dict[str, List[nn.Parameter]]]:
    """Build audited AdamW groups without changing the default update equation."""

    if not np.isfinite(float(lr)) or float(lr) < 0.0:
        raise ValueError("Stage B learning rate must be finite and non-negative")
    if not np.isfinite(float(weight_decay)) or float(weight_decay) < 0.0:
        raise ValueError("Stage B weight decay must be finite and non-negative")
    buckets: Dict[str, List[nn.Parameter]] = {
        group: [] for group in STAGE_B_OPTIMIZER_GROUPS
    }
    names: Dict[str, List[str]] = {group: [] for group in STAGE_B_OPTIMIZER_GROUPS}
    seen: set[int] = set()
    for parameter_name, parameter in model.named_parameters():
        parameter_id = id(parameter)
        if parameter_id in seen:
            raise ValueError(f"duplicate Stage B parameter object: {parameter_name!r}")
        seen.add(parameter_id)
        group = stage_b_optimizer_group_name(str(parameter_name))
        buckets[group].append(parameter)
        names[group].append(str(parameter_name))
    empty = [group for group, parameters in buckets.items() if not parameters]
    if empty:
        raise ValueError("Stage B optimizer groups are empty: " + ", ".join(empty))

    lr_by_group = {
        "classifier": float(lr),
        "moe_gating": float(lr) * float(gate_lr_multiplier),
        "experts": float(lr) * float(expert_lr_multiplier),
        "shared_embedding": float(lr) * float(shared_embedding_lr_multiplier),
    }
    optimizer_groups: List[Dict[str, Any]] = []
    metadata: Dict[str, Dict[str, Any]] = {}
    for group in STAGE_B_OPTIMIZER_GROUPS:
        parameters = buckets[group]
        if no_decay_gates:
            decay_params = [
                p for n, p in zip(names[group], parameters) if not is_no_weight_decay_parameter(n, p)
            ]
            no_decay_params = [
                p for n, p in zip(names[group], parameters) if is_no_weight_decay_parameter(n, p)
            ]
            if decay_params:
                optimizer_groups.append(
                    {
                        "params": decay_params,
                        "lr": lr_by_group[group],
                        "weight_decay": float(weight_decay),
                        "stage_b_group_name": group,
                    }
                )
            if no_decay_params:
                optimizer_groups.append(
                    {
                        "params": no_decay_params,
                        "lr": lr_by_group[group],
                        "weight_decay": 0.0,
                        "stage_b_group_name": group,
                    }
                )
        else:
            optimizer_groups.append(
                {
                    "params": parameters,
                    "lr": lr_by_group[group],
                    "weight_decay": float(weight_decay),
                    "stage_b_group_name": group,
                }
            )
        metadata[group] = {
            "parameter_count": int(sum(parameter.numel() for parameter in parameters)),
            "parameter_tensor_count": len(parameters),
            "parameter_names": names[group],
            "initial_lr": lr_by_group[group],
            "weight_decay": float(weight_decay),
            "first_optimizer_state_epoch": None,
        }
    if projector is not None:
        projector_parameters = list(projector.parameters())
        if projector_parameters:
            duplicate = [parameter for parameter in projector_parameters if id(parameter) in seen]
            if duplicate:
                raise ValueError("projector shares parameters with the Stage B model")
            optimizer_groups.append(
                {
                    "params": projector_parameters,
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "stage_b_group_name": "projector",
                }
            )
            buckets["projector"] = projector_parameters
            metadata["projector"] = {
                "parameter_count": int(
                    sum(parameter.numel() for parameter in projector_parameters)
                ),
                "parameter_tensor_count": len(projector_parameters),
                "parameter_names": [
                    f"projector.{name}" for name, _ in projector.named_parameters()
                ],
                "initial_lr": float(lr),
                "weight_decay": float(weight_decay),
                "first_optimizer_state_epoch": None,
            }
    return build_adamw(
        optimizer_groups,
        implementation=optimizer_impl,
        device=device,
    ), metadata, buckets


def apply_stage_b_trainability(
    model: nn.Module,
    *,
    epoch: int,
    head_gate_warmup_epochs: int,
) -> Tuple[str, Tuple[str, ...], int]:
    """Apply the one-based Stage B freeze schedule at an epoch boundary."""

    if int(epoch) < 1:
        raise ValueError("Stage B epoch must be one-based")
    representation_enabled = int(epoch) > int(head_gate_warmup_epochs)
    active: set[str] = set()
    trainable_count = 0
    for parameter_name, parameter in model.named_parameters():
        group = stage_b_optimizer_group_name(str(parameter_name))
        trainable = group in {"classifier", "moe_gating"} or representation_enabled
        parameter.requires_grad = bool(trainable)
        if trainable:
            active.add(group)
            trainable_count += int(parameter.numel())
    phase = "full_finetune" if representation_enabled else "head_gate_warmup"
    return phase, tuple(group for group in STAGE_B_OPTIMIZER_GROUPS if group in active), trainable_count


def stage_b_l2_sp_tensor_loss(
    model: nn.Module,
    reference: Mapping[str, torch.Tensor],
    groups: Sequence[str],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return parameter-count-normalized L2-SP using fused tensor-list ops."""

    selected = set(str(group) for group in groups)
    group_parameters: Dict[str, List[torch.Tensor]] = {}
    group_references: Dict[str, List[torch.Tensor]] = {}
    group_counts: Dict[str, int] = {}
    zero: Optional[torch.Tensor] = None
    for parameter_name, parameter in model.named_parameters():
        if zero is None:
            zero = parameter.sum() * 0.0
        group = parameter_group_name(str(parameter_name))
        if group not in selected:
            continue
        if parameter_name not in reference:
            raise ValueError(f"L2-SP reference is missing parameter {parameter_name!r}")
        baseline = reference[parameter_name]
        if baseline.shape != parameter.shape:
            raise ValueError(f"L2-SP reference shape mismatch for {parameter_name!r}")
        if baseline.device != parameter.device or baseline.dtype != parameter.dtype:
            baseline = baseline.to(device=parameter.device, dtype=parameter.dtype)
        group_parameters.setdefault(group, []).append(parameter)
        group_references.setdefault(group, []).append(baseline)
        group_counts[group] = group_counts.get(group, 0) + int(parameter.numel())
    missing_groups = sorted(selected.difference(group_parameters))
    if missing_groups:
        raise ValueError("L2-SP reference has no parameters for: " + ", ".join(missing_groups))
    if zero is None:
        raise ValueError("cannot compute L2-SP for a model without parameters")
    normalized: Dict[str, torch.Tensor] = {}
    for group in sorted(group_parameters):
        deltas = torch._foreach_sub(
            group_parameters[group],
            group_references[group],
        )
        delta_norms = torch._foreach_norm(deltas, 2)
        squared_norms = torch._foreach_mul(delta_norms, delta_norms)
        normalized[group] = torch.stack(list(squared_norms)).sum() / max(
            1, group_counts[group]
        )
    loss = torch.stack(list(normalized.values())).mean() if normalized else zero
    return loss, {
        group: value.detach() for group, value in normalized.items()
    }


def stage_b_l2_sp_loss(
    model: nn.Module,
    reference: Mapping[str, torch.Tensor],
    groups: Sequence[str],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compatibility API for calibration and callers expecting Python metrics."""
    loss, stats = stage_b_l2_sp_tensor_loss(model, reference, groups)
    return loss, {name: float(value.item()) for name, value in stats.items()}


def stage_b_route_anchor_loss(
    model: nn.Module,
    reference_gating_network: nn.Module,
    moe_details: Mapping[str, Any],
    *,
    tolerance: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Bound Stage B sigmoid routing drift while updating only the live gate."""

    if not np.isfinite(float(tolerance)) or not 0.0 <= float(tolerance) <= 1.0:
        raise ValueError("route-anchor tolerance must be finite and within [0, 1]")
    if not hasattr(model, "gating_network"):
        raise ValueError("model does not expose gating_network")
    names = [str(name) for name in moe_details.get("expert_names", [])]
    embeddings = moe_details.get("expert_embeddings")
    sparse_mask = moe_details.get("total_sparse_mask")
    if not names or not isinstance(embeddings, Mapping):
        raise ValueError("route anchor requires ordered expert embeddings")
    if not torch.is_tensor(sparse_mask) or sparse_mask.dim() != 2:
        raise ValueError("route anchor requires a rank-2 total_sparse_mask")
    ordered_embeddings = []
    for name in names:
        value = embeddings.get(name)
        if not torch.is_tensor(value) or value.dim() != 2:
            raise ValueError(f"invalid route-anchor embedding for {name!r}")
        ordered_embeddings.append(value.detach())
    z_detached = torch.cat(ordered_embeddings, dim=1)
    live_probabilities = torch.sigmoid(model.gating_network(z_detached))
    with torch.no_grad():
        reference_probabilities = torch.sigmoid(
            reference_gating_network(z_detached)
        )
    mask = sparse_mask.detach().to(
        device=live_probabilities.device,
        dtype=live_probabilities.dtype,
    )
    if live_probabilities.shape != reference_probabilities.shape:
        raise ValueError("live and reference gate output shapes differ")
    if mask.shape != live_probabilities.shape:
        raise ValueError("route-anchor sparse mask and gate output shapes differ")
    absolute_delta = torch.abs(live_probabilities - reference_probabilities)
    excess = F.relu(absolute_delta - float(tolerance)) * mask
    active_count = mask.sum().clamp_min(1.0)
    loss = torch.sum(excess**2) / active_count
    active_delta = absolute_delta[mask > 0.0]
    return loss, {
        "active_gate_count": float(active_delta.numel()),
        "absolute_delta_mean": (
            float(active_delta.detach().mean().item())
            if active_delta.numel()
            else 0.0
        ),
        "absolute_delta_max": (
            float(active_delta.detach().max().item())
            if active_delta.numel()
            else 0.0
        ),
        "violation_rate": (
            float((active_delta.detach() > float(tolerance)).float().mean().item())
            if active_delta.numel()
            else 0.0
        ),
    }


def resolve_layer_consistency_pairs(
    layer_pairs: Optional[Sequence[Any]],
    legacy_weight: float,
    legacy_min_valid_flows: int,
    available_experts: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Normalize configurable Stage-A expert pairs with a legacy-compatible default."""

    raw_pairs: Sequence[Any]
    if layer_pairs is None:
        raw_pairs = (
            {
                "experts": ("tcp_core", "tls_record"),
                "weight": float(legacy_weight),
                "min_valid_flows": int(legacy_min_valid_flows),
                "presence_scope": "independent_flow",
                "loss_mode": "flow_nt_xent",
                "weight_schedule": "constant",
                "warmup_epochs": 1,
            },
        )
    else:
        raw_pairs = layer_pairs
    resolved: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    available = {str(name) for name in available_experts} if available_experts else None
    for index, item in enumerate(raw_pairs):
        if isinstance(item, Mapping):
            experts = item.get("experts")
            weight = item.get("weight", legacy_weight)
            min_valid = item.get("min_valid_flows", legacy_min_valid_flows)
            presence_scope = item.get("presence_scope", "independent_flow")
            loss_mode = item.get("loss_mode", "flow_nt_xent")
            weight_schedule = item.get("weight_schedule", "constant")
            warmup_epochs = item.get("warmup_epochs", 1)
        else:
            values = list(item) if isinstance(item, Sequence) and not isinstance(item, str) else []
            if len(values) not in {2, 3, 4, 5, 6, 7, 8}:
                raise ValueError(
                    "layer consistency pair entries must be mappings or sequences of "
                    "(expert_a, expert_b[, weight[, min_valid_flows[, presence_scope"
                    "[, loss_mode[, weight_schedule[, warmup_epochs]]]]]])"
                )
            experts = values[:2]
            weight = values[2] if len(values) >= 3 else legacy_weight
            min_valid = values[3] if len(values) >= 4 else legacy_min_valid_flows
            presence_scope = values[4] if len(values) >= 5 else "independent_flow"
            loss_mode = values[5] if len(values) >= 6 else "flow_nt_xent"
            weight_schedule = values[6] if len(values) >= 7 else "constant"
            warmup_epochs = values[7] if len(values) >= 8 else 1
        if not isinstance(experts, Sequence) or isinstance(experts, str) or len(experts) != 2:
            raise ValueError(f"layer consistency pair {index} must contain exactly two experts")
        a, b = (str(experts[0]).strip(), str(experts[1]).strip())
        if not a or not b or a == b:
            raise ValueError(f"invalid layer consistency experts at index {index}: {(a, b)!r}")
        canonical = tuple(sorted((a, b)))
        if canonical in seen:
            raise ValueError(f"duplicate layer consistency pair: {(a, b)!r}")
        seen.add(canonical)
        weight = float(weight)
        min_valid = int(min_valid)
        if weight < 0.0:
            raise ValueError(f"layer consistency pair weight must be non-negative: {(a, b)!r}")
        if min_valid < 2:
            raise ValueError(f"layer consistency min_valid_flows must be at least 2: {(a, b)!r}")
        presence_scope = str(presence_scope).strip().lower()
        if presence_scope not in {"independent_flow", "shared_packet"}:
            raise ValueError(
                "layer consistency presence_scope must be independent_flow or "
                f"shared_packet: {(a, b)!r}"
            )
        loss_mode = str(loss_mode).strip().lower()
        if loss_mode not in {"flow_nt_xent", "positive_cosine"}:
            raise ValueError(
                "layer consistency loss_mode must be flow_nt_xent or positive_cosine: "
                f"{(a, b)!r}"
            )
        weight_schedule = str(weight_schedule).strip().lower()
        if weight_schedule not in {"constant", "linear_warmup"}:
            raise ValueError(
                "layer consistency weight_schedule must be constant or linear_warmup: "
                f"{(a, b)!r}"
            )
        warmup_epochs = int(warmup_epochs)
        if warmup_epochs < 1:
            raise ValueError("layer consistency warmup_epochs must be at least 1")
        if available is not None:
            missing = sorted({a, b} - available)
            if missing:
                raise ValueError(
                    f"layer consistency pair {(a, b)!r} references unavailable experts: {missing}"
                )
        resolved.append(
            {
                "experts": [a, b],
                "weight": weight,
                "min_valid_flows": min_valid,
                "presence_scope": presence_scope,
                "loss_mode": loss_mode,
                "weight_schedule": weight_schedule,
                "warmup_epochs": warmup_epochs,
                "name": f"{a}__{b}",
            }
        )
    return resolved


class ExpertProjectorMLP(nn.Module):
    def __init__(self, expert_names: List[str], student_dim: int, teacher_dim: int):
        super().__init__()
        hidden = max(student_dim, teacher_dim)
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(student_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, teacher_dim),
            )
            for name in expert_names
        })

    def forward(self, student_exp: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in student_exp.items():
            if k in self.projectors:
                out[k] = self.projectors[k](v)
        return out


def embedding_distill_loss_mse(
    student_exp: Dict[str, torch.Tensor],
    teacher_exp: Dict[str, torch.Tensor],
    projector: Optional[ExpertProjectorMLP],
) -> torch.Tensor:
    common = sorted(list(set(student_exp.keys()).intersection(set(teacher_exp.keys()))))
    if not common:
        any_tensor = next(iter(student_exp.values()))
        return torch.zeros((), device=any_tensor.device, dtype=any_tensor.dtype)
    losses = []
    for k in common:
        zs = student_exp[k]
        zt = teacher_exp[k].detach()
        if projector is not None:
            zs = projector.projectors[k](zs)
        losses.append(F.mse_loss(zs, zt))
    return torch.stack(losses).mean()


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z1.size(0) != z2.size(0):
        n = min(z1.size(0), z2.size(0))
        z1 = z1[:n]
        z2 = z2[:n]
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    n = z1.size(0)
    if n <= 1:
        return torch.zeros((), device=z1.device, dtype=z1.dtype)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.t()) / max(float(temperature), 1e-6)
    mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, -1e9)
    targets = torch.arange(n, device=z.device)
    targets = torch.cat([targets + n, targets], dim=0)
    return F.cross_entropy(sim, targets)


def masked_nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    valid: torch.Tensor,
    *,
    temperature: float = 0.2,
    min_valid: int = 2,
) -> torch.Tensor:
    """NT-Xent over valid rows without reading the valid count on the host."""
    if z1.shape != z2.shape or z1.dim() != 2:
        raise ValueError("masked NT-Xent inputs must have matching rank-2 shapes")
    valid = valid.to(device=z1.device, dtype=torch.bool).view(-1)
    if int(valid.numel()) != int(z1.size(0)):
        raise ValueError("masked NT-Xent validity mask has the wrong size")
    n = int(z1.size(0))
    if n <= 1:
        return z1.sum() * 0.0
    normalized = torch.cat(
        [F.normalize(z1, dim=1), F.normalize(z2, dim=1)],
        dim=0,
    )
    similarity = torch.mm(normalized, normalized.t()) / max(float(temperature), 1e-6)
    valid_twice = torch.cat([valid, valid], dim=0)
    candidate_mask = valid_twice.unsqueeze(0).expand(2 * n, -1)
    diagonal = torch.eye(2 * n, dtype=torch.bool, device=z1.device)
    similarity = similarity.masked_fill(~candidate_mask | diagonal, -1e9)
    targets = torch.arange(n, device=z1.device)
    targets = torch.cat([targets + n, targets], dim=0)
    row_losses = F.cross_entropy(similarity, targets, reduction="none")
    valid_count = valid.sum()
    mean_loss = (row_losses * valid_twice.to(row_losses.dtype)).sum() / (
        2 * valid_count.clamp_min(1).to(row_losses.dtype)
    )
    enough_rows = (valid_count >= int(min_valid)).to(row_losses.dtype)
    return mean_loss * enough_rows


def layer_consistency_loss(
    expert_dict_v1: Dict[str, torch.Tensor],
    expert_dict_v2: Dict[str, torch.Tensor],
    pair: Tuple[str, str] = ("tcp_core", "tls_record"),
    temperature: float = 0.2,
) -> torch.Tensor:
    a, b = pair
    if a not in expert_dict_v1 or b not in expert_dict_v1:
        return torch.zeros((), device=next(iter(expert_dict_v1.values())).device)
    if a not in expert_dict_v2 or b not in expert_dict_v2:
        return torch.zeros((), device=next(iter(expert_dict_v2.values())).device)
    l1 = nt_xent_loss(expert_dict_v1[a], expert_dict_v1[b], temperature=temperature)
    l2 = nt_xent_loss(expert_dict_v2[a], expert_dict_v2[b], temperature=temperature)
    return 0.5 * (l1 + l2)


def aggregate_packet_repr_by_flow(
    packet_repr: torch.Tensor,
    inverse_flow_index: torch.Tensor,
    num_flows: int,
    pool_mode: str = "max",
) -> torch.Tensor:
    if num_flows <= 0:
        return torch.empty((0, packet_repr.size(1)), device=packet_repr.device, dtype=packet_repr.dtype)
    if str(pool_mode).lower() == "mean":
        out = torch.zeros((num_flows, packet_repr.size(1)), dtype=packet_repr.dtype, device=packet_repr.device)
        out.index_add_(0, inverse_flow_index, packet_repr)
        cnt = torch.zeros((num_flows,), dtype=packet_repr.dtype, device=packet_repr.device)
        cnt.index_add_(0, inverse_flow_index, torch.ones((inverse_flow_index.size(0),), dtype=packet_repr.dtype, device=packet_repr.device))
        return out / cnt.clamp_min(1.0).unsqueeze(-1)
    out = torch.full((num_flows, packet_repr.size(1)), float("-inf"), dtype=packet_repr.dtype, device=packet_repr.device)
    idx_expand = inverse_flow_index.unsqueeze(-1).expand(-1, packet_repr.size(1))
    out.scatter_reduce_(0, idx_expand, packet_repr, reduce="amax", include_self=True)
    zero_rows = torch.isinf(out).all(dim=1)
    return torch.where(zero_rows.unsqueeze(-1), torch.zeros_like(out), out)


def get_expert_presence_mask(
    batch_dict: Dict[str, Any],
    expert_name: str,
    expected_packets: int,
) -> torch.Tensor:
    names = batch_dict.get("expert_presence_names")
    presence = batch_dict.get("expert_presence_mask")
    if names is None or presence is None:
        raise RuntimeError(
            "flow_presence layer consistency requires expert_presence_names "
            "and expert_presence_mask"
        )
    ordered_names = [str(name) for name in names]
    if expert_name not in ordered_names:
        raise RuntimeError(f"expert presence metadata is missing {expert_name!r}")
    if not torch.is_tensor(presence) or presence.dim() != 2:
        raise RuntimeError("expert_presence_mask must be a rank-2 tensor")
    if int(presence.size(0)) != int(expected_packets):
        raise RuntimeError(
            "expert presence packet dimension mismatch: "
            f"expected {expected_packets}, got {int(presence.size(0))}"
        )
    if int(presence.size(1)) != len(ordered_names):
        raise RuntimeError(
            "expert presence name dimension mismatch: "
            f"names={len(ordered_names)}, columns={int(presence.size(1))}"
        )
    return presence[:, ordered_names.index(expert_name)].to(dtype=torch.bool)


def aggregate_present_expert_repr_by_flow(
    packet_repr: torch.Tensor,
    inverse_flow_index: torch.Tensor,
    num_flows: int,
    packet_presence: torch.Tensor,
    pool_mode: str = "max",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if packet_repr.dim() != 2:
        raise ValueError("packet expert representation must be rank 2")
    if int(packet_repr.size(0)) != int(inverse_flow_index.numel()):
        raise ValueError("packet representation and flow index sizes differ")
    if int(packet_presence.numel()) != int(packet_repr.size(0)):
        raise ValueError("packet representation and presence sizes differ")
    packet_presence = packet_presence.to(device=packet_repr.device, dtype=torch.bool)
    inverse_flow_index = inverse_flow_index.to(device=packet_repr.device)
    valid_counts = torch.zeros(
        (num_flows,), dtype=torch.long, device=packet_repr.device
    )
    selected_flow = inverse_flow_index[packet_presence]
    valid_counts.index_add_(
        0,
        selected_flow,
        torch.ones_like(selected_flow, dtype=torch.long),
    )
    valid_flows = valid_counts > 0
    out = torch.zeros(
        (num_flows, packet_repr.size(1)),
        dtype=packet_repr.dtype,
        device=packet_repr.device,
    )
    selected_repr = packet_repr[packet_presence]
    if str(pool_mode).lower() == "mean":
        out.index_add_(0, selected_flow, selected_repr)
        out = out / valid_counts.clamp_min(1).to(packet_repr.dtype).unsqueeze(-1)
        return out, valid_flows

    max_out = torch.full_like(out, float("-inf"))
    max_out.scatter_reduce_(
        0,
        selected_flow.unsqueeze(-1).expand(-1, packet_repr.size(1)),
        selected_repr,
        reduce="amax",
        include_self=True,
    )
    max_out = torch.where(valid_flows.unsqueeze(-1), max_out, torch.zeros_like(max_out))
    return max_out, valid_flows


def _expand_position_budgets(
    values: Sequence[float] | float,
    num_bins: int,
    *,
    name: str,
) -> List[float]:
    if isinstance(values, (int, float)):
        resolved = [float(values)] * int(num_bins)
    else:
        resolved = [float(value) for value in values]
    if len(resolved) != int(num_bins):
        raise ValueError(f"{name} must contain exactly {num_bins} values")
    if any(not np.isfinite(value) or value < 0.0 for value in resolved):
        raise ValueError(f"{name} values must be finite and non-negative")
    return resolved


def tcp_anchor_effective_weight(
    base_weight: float,
    epoch: int,
    *,
    start_epoch: int = 1,
    warmup_epochs: int = 1,
) -> float:
    """Return the one-based epoch weight for delayed linear warmup."""

    if not np.isfinite(float(base_weight)) or float(base_weight) < 0.0:
        raise ValueError("base_weight must be finite and non-negative")
    if int(epoch) < 1 or int(start_epoch) < 1 or int(warmup_epochs) < 1:
        raise ValueError("epoch, start_epoch, and warmup_epochs must be at least 1")
    if int(epoch) < int(start_epoch):
        return 0.0
    progress = min(1.0, (int(epoch) - int(start_epoch) + 1) / int(warmup_epochs))
    return float(base_weight) * float(progress)


def tcp_anchor_influence_loss(
    model: nn.Module,
    moe_details: Mapping[str, Any],
    batch_dict: Mapping[str, Any],
    *,
    packets_per_flow: int,
    position_bin_edges: Sequence[float] = (0.0, 0.125, 0.25, 0.5, 1.0),
    record_budgets: Sequence[float] | float = 1.0,
    handshake_budgets: Sequence[float] | float = 1.0,
    total_budgets: Sequence[float] | float = 1.0,
    total_weight: float = 1.0,
    loss_mode: str = "ratio",
    epsilon: float = 1e-6,
    collect_detailed_telemetry: bool = True,
    return_ratio_samples: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Bound TLS fusion influence while updating only the gate.

    Expert representations are detached. Ratio mode also detaches the TCP
    denominator for backward compatibility; bounded-share mode keeps all gate
    contributions differentiable so it can restore TCP or suppress TLS. The
    auxiliary forward therefore gives this loss gradients only for gate parameters.
    """

    if int(packets_per_flow) < 1:
        raise ValueError("packets_per_flow must be at least 1")
    if not np.isfinite(float(total_weight)) or float(total_weight) < 0.0:
        raise ValueError("total_weight must be finite and non-negative")
    if not np.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    loss_mode = str(loss_mode).strip().lower()
    if loss_mode not in {"ratio", "bounded_share"}:
        raise ValueError("loss_mode must be 'ratio' or 'bounded_share'")
    collect_detailed_telemetry = bool(
        collect_detailed_telemetry or return_ratio_samples
    )
    edges = [float(value) for value in position_bin_edges]
    if (
        len(edges) < 2
        or edges[0] != 0.0
        or edges[-1] != 1.0
        or any(not np.isfinite(value) for value in edges)
        or any(right <= left for left, right in zip(edges, edges[1:]))
    ):
        raise ValueError(
            "position_bin_edges must be finite, strictly increasing, and span [0, 1]"
        )
    num_bins = len(edges) - 1
    budgets = {
        "tls_record": _expand_position_budgets(
            record_budgets, num_bins, name="record_budgets"
        ),
        "tls_handshake": _expand_position_budgets(
            handshake_budgets, num_bins, name="handshake_budgets"
        ),
        "total": _expand_position_budgets(
            total_budgets, num_bins, name="total_budgets"
        ),
    }

    names = [str(name) for name in moe_details.get("expert_names", [])]
    embeddings = moe_details.get("expert_embeddings")
    sparse_mask = moe_details.get("total_sparse_mask")
    required = {"tcp_core", "tls_record", "tls_handshake"}
    if not required.issubset(names):
        raise ValueError(f"MoE details are missing required experts: {sorted(required - set(names))}")
    if not isinstance(embeddings, Mapping):
        raise ValueError("MoE details are missing expert_embeddings")
    if not torch.is_tensor(sparse_mask) or sparse_mask.dim() != 2:
        raise ValueError("MoE details are missing a rank-2 total_sparse_mask")
    if int(sparse_mask.size(1)) != len(names):
        raise ValueError("MoE detail names and sparse-mask width differ")
    if not hasattr(model, "gating_network"):
        raise ValueError("model does not expose gating_network")

    ordered_embeddings = []
    for name in names:
        value = embeddings.get(name)
        if not torch.is_tensor(value) or value.dim() != 2:
            raise ValueError(f"invalid expert embedding for {name!r}")
        ordered_embeddings.append(value)
    batch_size = int(ordered_embeddings[0].size(0))
    if any(int(value.size(0)) != batch_size for value in ordered_embeddings):
        raise ValueError("expert embedding batch sizes differ")

    flow_ids = batch_dict.get("flow_ids")
    packet_positions = batch_dict.get("packet_positions")
    if not torch.is_tensor(flow_ids) or flow_ids.dim() != 1:
        raise ValueError("TCP-anchor regularization requires rank-1 flow_ids")
    if not torch.is_tensor(packet_positions) or packet_positions.dim() != 1:
        raise ValueError("TCP-anchor regularization requires rank-1 packet_positions")
    if int(flow_ids.numel()) != batch_size or int(packet_positions.numel()) != batch_size:
        raise ValueError("flow ids, packet positions, and expert embeddings must align")

    z_detached = torch.cat([value.detach() for value in ordered_embeddings], dim=1)
    gate_logits = model.gating_network(z_detached)
    gate_weights = torch.sigmoid(gate_logits) * sparse_mask.detach().to(gate_logits.dtype)
    if bool(getattr(model, "renormalize_sparse_weights", False)):
        gate_weights = gate_weights / gate_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

    contribution_by_name = {
        name: gate_weights[:, index]
        * ordered_embeddings[index].detach().norm(p=2, dim=1)
        for index, name in enumerate(names)
    }
    device = gate_logits.device
    flow_ids = flow_ids.to(device=device)
    packet_positions = packet_positions.to(device=device)
    _, inverse_flow = torch.unique(flow_ids, sorted=False, return_inverse=True)
    num_flows = int(inverse_flow.max().item()) + 1 if inverse_flow.numel() else 0
    normalized_position = packet_positions.to(gate_logits.dtype) / float(
        max(int(packets_per_flow) - 1, 1)
    )
    valid_position = (packet_positions >= 0) & (packet_positions < int(packets_per_flow))
    inner_edges = torch.tensor(edges[1:-1], device=device, dtype=gate_logits.dtype)
    bin_indices = torch.bucketize(normalized_position, inner_edges, right=False)

    losses: List[torch.Tensor] = []
    ratio_values: Dict[str, List[torch.Tensor]] = {
        "tls_record": [],
        "tls_handshake": [],
        "total": [],
    }
    telemetry_values_by_bin: Dict[str, List[List[torch.Tensor]]] = {
        name: [[] for _ in range(num_bins)]
        for name in (
            "tls_record",
            "tls_handshake",
            "total",
            "tcp_core_contribution",
            "tls_record_contribution",
            "tls_handshake_contribution",
            "tls_total_contribution",
            "tls_record_share",
            "tls_handshake_share",
            "tls_total_share",
        )
    }
    violations = {"tls_record": 0, "tls_handshake": 0, "total": 0}
    valid_flow_bins = 0
    for bin_index in range(num_bins):
        selected = valid_position & (bin_indices == bin_index)
        if not selected.any() or num_flows <= 0:
            continue
        tcp_sum = torch.zeros(num_flows, device=device, dtype=gate_logits.dtype)
        record_sum = torch.zeros_like(tcp_sum)
        handshake_sum = torch.zeros_like(tcp_sum)
        selected_flows = inverse_flow[selected]
        tcp_sum.index_add_(0, selected_flows, contribution_by_name["tcp_core"][selected])
        record_sum.index_add_(0, selected_flows, contribution_by_name["tls_record"][selected])
        handshake_sum.index_add_(
            0, selected_flows, contribution_by_name["tls_handshake"][selected]
        )
        packet_count = torch.zeros(num_flows, device=device, dtype=gate_logits.dtype)
        packet_count.index_add_(
            0,
            selected_flows,
            torch.ones_like(selected_flows, dtype=gate_logits.dtype),
        )
        observed = packet_count > 0
        share_ratios: Dict[str, torch.Tensor] = {}
        if observed.any():
            tls_sum = record_sum + handshake_sum
            fusion_sum = tcp_sum + tls_sum
            share_ratios = {
                "tls_record": record_sum[observed]
                / fusion_sum[observed].clamp_min(float(epsilon)),
                "tls_handshake": handshake_sum[observed]
                / fusion_sum[observed].clamp_min(float(epsilon)),
                "total": tls_sum[observed]
                / fusion_sum[observed].clamp_min(float(epsilon)),
            }
            absolute_and_share = {
                "tcp_core_contribution": tcp_sum[observed],
                "tls_record_contribution": record_sum[observed],
                "tls_handshake_contribution": handshake_sum[observed],
                "tls_total_contribution": tls_sum[observed],
                "tls_record_share": share_ratios["tls_record"],
                "tls_handshake_share": share_ratios["tls_handshake"],
                "tls_total_share": share_ratios["total"],
            }
            if collect_detailed_telemetry:
                for name, values in absolute_and_share.items():
                    telemetry_values_by_bin[name][bin_index].append(values.detach())
        valid = tcp_sum.detach() > float(epsilon)
        ratios: Dict[str, torch.Tensor] = {}
        if valid.any():
            denominator = tcp_sum.detach()[valid].clamp_min(float(epsilon))
            ratios = {
                "tls_record": record_sum[valid] / denominator,
                "tls_handshake": handshake_sum[valid] / denominator,
            }
            ratios["total"] = ratios["tls_record"] + ratios["tls_handshake"]
            valid_flow_bins += int(valid.sum().item())
            for name, ratio in ratios.items():
                ratio_values[name].append(ratio.detach())
                if collect_detailed_telemetry:
                    telemetry_values_by_bin[name][bin_index].append(ratio.detach())
        objective_values = ratios if loss_mode == "ratio" else share_ratios
        for name, values in objective_values.items():
            excess = F.relu(values - float(budgets[name][bin_index]))
            term = torch.mean(excess**2)
            losses.append(float(total_weight) * term if name == "total" else term)
            violations[name] += int((excess.detach() > 0).sum().item())

    zero = gate_logits.sum() * 0.0
    loss = torch.stack(losses).mean() if losses else zero
    stats: Dict[str, Any] = {
        "valid_flow_bins": int(valid_flow_bins),
        "position_bins": int(num_bins),
        "packets_per_flow": int(packets_per_flow),
    }
    for name, tensors in ratio_values.items():
        merged = torch.cat(tensors) if tensors else torch.empty(0, device=device)
        stats[f"{name}_ratio_mean"] = (
            float(merged.mean().item()) if merged.numel() else 0.0
        )
        stats[f"{name}_ratio_max"] = (
            float(merged.max().item()) if merged.numel() else 0.0
        )
        stats[f"{name}_violations"] = int(violations[name])
        if not collect_detailed_telemetry:
            continue
        for bin_index, bin_tensors in enumerate(telemetry_values_by_bin[name]):
            bin_values = (
                torch.cat(bin_tensors)
                if bin_tensors
                else torch.empty(0, device=device)
            )
            prefix = f"{name}_bin_{bin_index}"
            stats[f"{prefix}_count"] = int(bin_values.numel())
            for quantile_name, quantile in (
                ("p10", 0.10),
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
            ):
                stats[f"{prefix}_{quantile_name}"] = (
                    float(torch.quantile(bin_values.float(), quantile).item())
                    if bin_values.numel()
                    else 0.0
                )
    for name in (() if not collect_detailed_telemetry else (
        "tcp_core_contribution",
        "tls_record_contribution",
        "tls_handshake_contribution",
        "tls_total_contribution",
        "tls_record_share",
        "tls_handshake_share",
        "tls_total_share",
    )):
        for bin_index, bin_tensors in enumerate(telemetry_values_by_bin[name]):
            bin_values = (
                torch.cat(bin_tensors)
                if bin_tensors
                else torch.empty(0, device=device)
            )
            prefix = f"{name}_bin_{bin_index}"
            stats[f"{prefix}_count"] = int(bin_values.numel())
            stats[f"{prefix}_mean"] = (
                float(bin_values.float().mean().item()) if bin_values.numel() else 0.0
            )
            for quantile_name, quantile in (
                ("p10", 0.10),
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
            ):
                stats[f"{prefix}_{quantile_name}"] = (
                    float(torch.quantile(bin_values.float(), quantile).item())
                    if bin_values.numel()
                    else 0.0
                )
    if return_ratio_samples:
        stats["ratio_samples"] = {
            name: {
                str(bin_index): (
                    torch.cat(bin_tensors).float().cpu().tolist()
                    if bin_tensors
                    else []
                )
                for bin_index, bin_tensors in enumerate(per_bin)
            }
            for name, per_bin in telemetry_values_by_bin.items()
        }
    return loss, stats


def _accumulate_tcp_anchor_samples(
    accumulator: Dict[str, Dict[str, List[float]]],
    samples: Mapping[str, Any],
) -> None:
    for expert_name, per_bin in samples.items():
        expert_bins = accumulator.setdefault(str(expert_name), {})
        for bin_index, values in dict(per_bin).items():
            expert_bins.setdefault(str(bin_index), []).extend(
                float(value) for value in values
            )


def _write_tcp_anchor_epoch_quantiles(
    record: Dict[str, float],
    samples: Mapping[str, Mapping[str, Sequence[float]]],
) -> None:
    for expert_name, per_bin in samples.items():
        for bin_index, values in per_bin.items():
            array = np.asarray(list(values), dtype=np.float64)
            prefix = f"tcp_anchor_epoch_{expert_name}_bin_{bin_index}"
            record[f"{prefix}_count"] = float(array.size)
            for quantile_name, quantile in (
                ("p10", 0.10),
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
            ):
                record[f"{prefix}_{quantile_name}"] = (
                    float(np.quantile(array, quantile)) if array.size else 0.0
                )


def flow_presence_layer_consistency_loss(
    expert_dict_v1: Dict[str, torch.Tensor],
    expert_dict_v2: Dict[str, torch.Tensor],
    batch_dict: Dict[str, Any],
    inverse_flow_index: torch.Tensor,
    num_flows: int,
    pair: Tuple[str, str] = ("tcp_core", "tls_record"),
    temperature: float = 0.2,
    pool_mode: str = "max",
    min_valid_flows: int = 2,
    presence_scope: str = "independent_flow",
    loss_mode: str = "flow_nt_xent",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    a, b = pair
    for expert_dict in (expert_dict_v1, expert_dict_v2):
        if a not in expert_dict or b not in expert_dict:
            any_tensor = next(iter(expert_dict.values()))
            return any_tensor.sum() * 0.0, {
                "valid_flows": 0,
                "skipped": 1,
            }

    packet_count = int(expert_dict_v1[a].size(0))
    presence_a = get_expert_presence_mask(batch_dict, a, packet_count)
    presence_b = get_expert_presence_mask(batch_dict, b, packet_count)
    presence_scope = str(presence_scope).strip().lower()
    if presence_scope not in {"independent_flow", "shared_packet"}:
        raise ValueError(f"unsupported layer presence_scope: {presence_scope!r}")
    loss_mode = str(loss_mode).strip().lower()
    if loss_mode not in {"flow_nt_xent", "positive_cosine"}:
        raise ValueError(f"unsupported layer loss_mode: {loss_mode!r}")
    shared_presence = presence_a & presence_b
    aggregate_presence_a = shared_presence if presence_scope == "shared_packet" else presence_a
    aggregate_presence_b = shared_presence if presence_scope == "shared_packet" else presence_b
    view_losses: List[torch.Tensor] = []
    valid_count = torch.zeros((), dtype=torch.long, device=inverse_flow_index.device)
    for expert_dict in (expert_dict_v1, expert_dict_v2):
        flow_a, valid_a = aggregate_present_expert_repr_by_flow(
            expert_dict[a],
            inverse_flow_index,
            num_flows,
            aggregate_presence_a,
            pool_mode=pool_mode,
        )
        flow_b, valid_b = aggregate_present_expert_repr_by_flow(
            expert_dict[b],
            inverse_flow_index,
            num_flows,
            aggregate_presence_b,
            pool_mode=pool_mode,
        )
        valid = valid_a & valid_b
        valid_count = valid.sum()
        if loss_mode == "positive_cosine":
            row_losses = 1.0 - F.cosine_similarity(flow_a, flow_b, dim=1)
            mean_loss = (row_losses * valid.to(row_losses.dtype)).sum() / valid_count.clamp_min(1)
            view_losses.append(
                mean_loss * (valid_count >= int(min_valid_flows)).to(mean_loss.dtype)
            )
        else:
            view_losses.append(
                masked_nt_xent_loss(
                    flow_a,
                    flow_b,
                    valid,
                    temperature=temperature,
                    min_valid=int(min_valid_flows),
                )
            )
    return torch.stack(view_losses).mean(), {
        "valid_flows": valid_count,
        "skipped": (valid_count < int(min_valid_flows)).to(dtype=torch.long),
        "shared_packets": shared_presence.sum(),
    }


def layer_pair_effective_weight(pair_cfg: Mapping[str, Any], epoch_number: int) -> float:
    target = float(pair_cfg["weight"])
    schedule = str(pair_cfg.get("weight_schedule", "constant")).lower()
    if schedule == "constant":
        return target
    if schedule == "linear_warmup":
        warmup_epochs = max(1, int(pair_cfg.get("warmup_epochs", 1)))
        return target * min(max(int(epoch_number), 0) / warmup_epochs, 1.0)
    raise ValueError(f"unsupported layer weight_schedule: {schedule!r}")


@torch.no_grad()
def evaluate_flow(
    model: HierarchicalMoE,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    exp_tag: str,
    drop_field_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_items = 0

    for batch in tqdm(dataloader, desc=f"[{exp_tag}] Eval", leave=True):
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
        any_key = get_primary_expert_key(batch)
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids", None)
        if flow_ids is None:
            raise RuntimeError("flow_ids missing in batch")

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
        gt = flow_labels.detach().cpu()
        for t, p in zip(gt.view(-1), pred.view(-1)):
            if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
                cm[int(t), int(p)] += 1
        del batch, labels, flow_ids, logits, flow_logits, flow_labels, loss, pred, gt

    metrics = calculate_metrics(cm)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics


@torch.no_grad()
def evaluate_flow_with_cm(
    model: HierarchicalMoE,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    exp_tag: str,
    drop_field_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, float], torch.Tensor]:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_items = 0
    for batch in tqdm(dataloader, desc=f"[{exp_tag}] Eval", leave=True):
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
        any_key = get_primary_expert_key(batch)
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids", None)
        if flow_ids is None:
            raise RuntimeError("flow_ids missing in batch")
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
        gt = flow_labels.detach().cpu()
        for t, p in zip(gt.view(-1), pred.view(-1)):
            if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
                cm[int(t), int(p)] += 1
    metrics = calculate_metrics(cm)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics, cm


def train_ssl_stage_a(
    model: HierarchicalMoE,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    sink_meta: Dict[str, Any],
    device: torch.device,
    num_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    exp_tag: str,
    eval_every_n_epochs: int,
    temperature: float,
    lambda_inst: float,
    lambda_layer: float,
    enable_layer_consistency: bool,
    mask_ratio: float,
    enable_sink_edge_drop: bool,
    sink_drop_prob: float,
    flow_pool_mode: str,
    teacher_model: Optional[HierarchicalMoE] = None,
    projector: Optional[ExpertProjectorMLP] = None,
    lambda_emb: float = 0.0,
    best_ckpt_path: Optional[Path] = None,
    last_ckpt_path: Optional[Path] = None,
    teacher_collate_fn: Optional[Any] = None,
    drop_field_names: Optional[List[str]] = None,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
    selection_policy: str = "fixed_last",
    selected_ckpt_path: Optional[Path] = None,
    selection_audit_path: Optional[Path] = None,
    ssl_objective_version: str = "ssl_fixed_last_flow_presence_v3",
    layer_consistency_mode: str = "flow_presence",
    layer_min_valid_flows: int = 2,
    ssl_mask_semantics: str = "zero_legacy",
    layer_consistency_pairs: Optional[Sequence[Any]] = None,
    enable_diagnostics: bool = False,
    gradient_diagnostics_every_n_epochs: int = 5,
    gradient_diagnostics_batches: int = 1,
    tcp_anchor_weight: float = 0.0,
    enable_tcp_anchor_telemetry: bool = False,
    tcp_anchor_packets_per_flow: int = 32,
    tcp_anchor_position_bin_edges: Sequence[float] = (0.0, 0.125, 0.25, 0.5, 1.0),
    tcp_anchor_record_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_handshake_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_total_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_total_weight: float = 1.0,
    tcp_anchor_loss_mode: str = "ratio",
    tcp_anchor_telemetry_mode: str = "full",
    tcp_anchor_start_epoch: int = 1,
    tcp_anchor_warmup_epochs: int = 1,
    training_precision: str = "fp32",
    optimizer_impl: str = "adamw",
    concat_two_ssl_views: bool = False,
    telemetry_every_n_epochs: int = 5,
    telemetry_batches_per_epoch: int = 1,
    gradient_accumulation_steps: int = 1,
    empty_cache_every_n_epochs: int = 1,
    checkpoint_every_n_epochs: int = 5,
    keep_recent_checkpoints: int = 2,
    periodic_checkpoint_dir: Optional[Path] = None,
    resume_checkpoint_path: Optional[Path] = None,
    memory_guard_enabled: bool = True,
    reserved_memory_limit_ratio: float = 0.94,
    allocated_memory_limit_ratio: float = 0.70,
    memory_growth_warmup_steps: int = 128,
    memory_growth_window_steps: int = 256,
    max_allocated_growth_bytes: int = 256 * 1024 * 1024,
    max_reserved_growth_bytes: int = 1024 * 1024 * 1024,
    post_cleanup_reserved_limit_bytes: int = 1024 * 1024 * 1024,
    batch_stall_factor: float = 10.0,
    minimum_stall_seconds: float = 30.0,
    heartbeat_every_n_steps: int = 10,
    heartbeat_path: Optional[Path] = None,
    profile_warmup_steps: int = 0,
    profile_measured_steps: int = 0,
    augmentation_copy_mode: str = "full",
    no_decay_gates: bool = False,
) -> Dict[str, Any]:
    if augmentation_copy_mode not in {"full", "selective"}:
        raise ValueError("augmentation_copy_mode must be full or selective")
    selection_policy = str(selection_policy).strip().lower()
    valid_selection_policies = {"fixed_last", "legacy_val_f1"}
    if selection_policy not in valid_selection_policies:
        raise ValueError(
            f"unsupported Stage A selection policy {selection_policy!r}; "
            f"expected one of {sorted(valid_selection_policies)}"
        )
    effective_metadata = {
        **(checkpoint_metadata or {}),
        "stage_a_selection_policy": selection_policy,
        "ssl_objective_version": str(ssl_objective_version),
        "layer_consistency_mode": str(layer_consistency_mode),
    }
    layer_consistency_mode = str(layer_consistency_mode).strip().lower()
    valid_layer_modes = {"off", "packet_legacy", "flow_presence"}
    if layer_consistency_mode not in valid_layer_modes:
        raise ValueError(
            f"unsupported layer consistency mode {layer_consistency_mode!r}; "
            f"expected one of {sorted(valid_layer_modes)}"
        )
    ssl_mask_semantics = str(ssl_mask_semantics).strip().lower()
    if ssl_mask_semantics not in {"zero_legacy", "explicit_token"}:
        raise ValueError(f"unsupported SSL mask semantics: {ssl_mask_semantics!r}")
    effective_metadata["ssl_mask_semantics"] = ssl_mask_semantics
    if layer_consistency_mode == "off":
        if enable_layer_consistency:
            raise ValueError(
                "layer_consistency_mode='off' requires enable_layer_consistency=False"
            )
        if layer_consistency_pairs:
            raise ValueError(
                "layer_consistency_mode='off' cannot be combined with layer pairs"
            )
        resolved_layer_pairs = []
    else:
        resolved_layer_pairs = resolve_layer_consistency_pairs(
            layer_consistency_pairs,
            legacy_weight=lambda_layer,
            legacy_min_valid_flows=layer_min_valid_flows,
            available_experts=list(sink_meta) or None,
        )
    effective_metadata["stage_a_layer_pairs"] = resolved_layer_pairs
    if int(gradient_diagnostics_every_n_epochs) < 1:
        raise ValueError("gradient_diagnostics_every_n_epochs must be at least 1")
    if int(gradient_diagnostics_batches) < 0:
        raise ValueError("gradient_diagnostics_batches must be non-negative")
    effective_metadata["gradient_diagnostics_every_n_epochs"] = int(
        gradient_diagnostics_every_n_epochs
    )
    effective_metadata["gradient_diagnostics_batches"] = int(gradient_diagnostics_batches)
    if not np.isfinite(float(tcp_anchor_weight)) or float(tcp_anchor_weight) < 0.0:
        raise ValueError("tcp_anchor_weight must be finite and non-negative")
    tcp_anchor_effective_weight(
        tcp_anchor_weight,
        1,
        start_epoch=tcp_anchor_start_epoch,
        warmup_epochs=tcp_anchor_warmup_epochs,
    )
    tcp_anchor_loss_mode = str(tcp_anchor_loss_mode).strip().lower()
    if tcp_anchor_loss_mode not in {"ratio", "bounded_share"}:
        raise ValueError("tcp_anchor_loss_mode must be ratio or bounded_share")
    tcp_anchor_telemetry_mode = str(tcp_anchor_telemetry_mode).strip().lower()
    if tcp_anchor_telemetry_mode not in {"summary", "full"}:
        raise ValueError("tcp_anchor_telemetry_mode must be summary or full")
    if int(telemetry_every_n_epochs) < 1 or int(telemetry_batches_per_epoch) < 0:
        raise ValueError("telemetry sampling intervals must be positive/non-negative")
    if int(gradient_accumulation_steps) < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    if int(empty_cache_every_n_epochs) < 0:
        raise ValueError("empty_cache_every_n_epochs must be non-negative")
    if int(checkpoint_every_n_epochs) < 0:
        raise ValueError("checkpoint_every_n_epochs must be non-negative")
    if int(keep_recent_checkpoints) < 1:
        raise ValueError("keep_recent_checkpoints must be at least 1")
    if not 0.0 < float(reserved_memory_limit_ratio) <= 1.0:
        raise ValueError("reserved_memory_limit_ratio must be in (0, 1]")
    if not 0.0 < float(allocated_memory_limit_ratio) <= 1.0:
        raise ValueError("allocated_memory_limit_ratio must be in (0, 1]")
    if int(memory_growth_warmup_steps) < 0 or int(memory_growth_window_steps) < 1:
        raise ValueError("memory growth warmup/window must be non-negative/positive")
    if min(
        int(max_allocated_growth_bytes),
        int(max_reserved_growth_bytes),
        int(post_cleanup_reserved_limit_bytes),
    ) < 0:
        raise ValueError("memory growth and cleanup byte limits must be non-negative")
    if int(heartbeat_every_n_steps) < 0:
        raise ValueError("heartbeat_every_n_steps must be non-negative")
    if float(batch_stall_factor) <= 1.0 or float(minimum_stall_seconds) <= 0.0:
        raise ValueError("batch stall limits must be positive and factor must exceed 1")
    if int(profile_warmup_steps) < 0 or int(profile_measured_steps) < 0:
        raise ValueError("Stage A profiler step counts must be non-negative")
    training_precision = str(training_precision).strip().lower()
    if training_precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("training_precision must be fp32, bf16, or fp16")
    if device.type != "cuda" and training_precision != "fp32":
        training_precision = "fp32"
    autocast_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[training_precision]
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and training_precision == "fp16"),
    )
    tcp_anchor_objective_enabled = float(tcp_anchor_weight) > 0.0
    effective_metadata["tcp_anchor_regularization"] = {
        "enabled": float(tcp_anchor_weight) > 0.0,
        "telemetry": bool(enable_tcp_anchor_telemetry),
        "weight": float(tcp_anchor_weight),
        "loss_mode": str(tcp_anchor_loss_mode),
        "telemetry_mode": str(tcp_anchor_telemetry_mode),
        "start_epoch": int(tcp_anchor_start_epoch),
        "warmup_epochs": int(tcp_anchor_warmup_epochs),
        "packets_per_flow": int(tcp_anchor_packets_per_flow),
        "position_bin_edges": [float(value) for value in tcp_anchor_position_bin_edges],
        "record_budgets": [float(value) for value in _expand_position_budgets(
            tcp_anchor_record_budgets,
            len(tcp_anchor_position_bin_edges) - 1,
            name="tcp_anchor_record_budgets",
        )],
        "handshake_budgets": [float(value) for value in _expand_position_budgets(
            tcp_anchor_handshake_budgets,
            len(tcp_anchor_position_bin_edges) - 1,
            name="tcp_anchor_handshake_budgets",
        )],
        "total_budgets": [float(value) for value in _expand_position_budgets(
            tcp_anchor_total_budgets,
            len(tcp_anchor_position_bin_edges) - 1,
            name="tcp_anchor_total_budgets",
        )],
        "total_weight": float(tcp_anchor_total_weight),
        "telemetry_every_n_epochs": int(telemetry_every_n_epochs),
        "telemetry_batches_per_epoch": int(telemetry_batches_per_epoch),
    }
    effective_metadata["stage_a_efficiency"] = {
        "training_precision": training_precision,
        "optimizer_impl": str(optimizer_impl),
        "concat_two_ssl_views": bool(concat_two_ssl_views),
        "augmentation_copy_mode": augmentation_copy_mode,
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "empty_cache_every_n_epochs": int(empty_cache_every_n_epochs),
        "checkpoint_every_n_epochs": int(checkpoint_every_n_epochs),
        "keep_recent_checkpoints": int(keep_recent_checkpoints),
        "memory_guard_enabled": bool(memory_guard_enabled),
        "reserved_memory_limit_ratio": float(reserved_memory_limit_ratio),
        "allocated_memory_limit_ratio": float(allocated_memory_limit_ratio),
        "memory_growth_warmup_steps": int(memory_growth_warmup_steps),
        "memory_growth_window_steps": int(memory_growth_window_steps),
        "max_allocated_growth_bytes": int(max_allocated_growth_bytes),
        "max_reserved_growth_bytes": int(max_reserved_growth_bytes),
        "post_cleanup_reserved_limit_bytes": int(post_cleanup_reserved_limit_bytes),
        "heartbeat_every_n_steps": int(heartbeat_every_n_steps),
        "batch_stall_factor": float(batch_stall_factor),
        "minimum_stall_seconds": float(minimum_stall_seconds),
        "profile_warmup_steps": int(profile_warmup_steps),
        "profile_measured_steps": int(profile_measured_steps),
    }
    resume_contract = {
        "stage_a_selection_policy": effective_metadata["stage_a_selection_policy"],
        "ssl_objective_version": effective_metadata["ssl_objective_version"],
        "layer_consistency_mode": effective_metadata["layer_consistency_mode"],
        "stage_a_layer_pairs": effective_metadata["stage_a_layer_pairs"],
        "ssl_mask_semantics": effective_metadata["ssl_mask_semantics"],
        "training_precision": training_precision,
        "concat_two_ssl_views": bool(concat_two_ssl_views),
        "augmentation_copy_mode": augmentation_copy_mode,
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
    }
    effective_metadata["stage_a_resume_contract"] = resume_contract
    if no_decay_gates:
        named_all = list(model.named_parameters())
        if projector is not None:
            named_all += [(f"projector.{n}", p) for n, p in projector.named_parameters()]
        stage_a_groups = build_stabilized_adamw_groups(
            named_all,
            base_lr=lr,
            weight_decay=weight_decay,
            no_decay_gates=True,
        )
        optimizer = build_adamw(
            stage_a_groups,
            implementation=optimizer_impl,
            device=device,
        )
        params = [p for g in optimizer.param_groups for p in g["params"]]
    else:
        params = list(model.parameters())
        if projector is not None:
            params += list(projector.parameters())
        optimizer = build_adamw(
            params,
            lr=lr,
            weight_decay=weight_decay,
            implementation=optimizer_impl,
            device=device,
        )
    best_state = None
    best_projector_state = None
    best_val_f1 = -1.0
    best_epoch: Optional[int] = None
    history: List[Dict[str, float]] = []
    objective_gradient_warnings: List[Dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    stage_started_at = time.perf_counter()
    completed_steps = 0
    start_epoch = 0
    periodic_paths: List[Path] = []
    allocated_step_history: List[int] = []
    reserved_step_history: List[int] = []
    cleanup_reserved_history: List[int] = []
    effective_heartbeat_path = heartbeat_path or (
        periodic_checkpoint_dir / "stage_a_heartbeat.json"
        if periodic_checkpoint_dir is not None
        else None
    )
    global_cuda_peak_allocated = 0
    global_cuda_peak_reserved = 0
    cuda_timer = StageACudaTimer(
        device=device,
        warmup_steps=int(profile_warmup_steps),
        measured_steps=int(profile_measured_steps),
    )

    if resume_checkpoint_path is not None:
        resume_checkpoint_path = Path(resume_checkpoint_path)
        resume_payload = torch.load(
            resume_checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        if str(resume_payload.get("checkpoint_kind")) != "stage_a_periodic":
            raise ValueError("Stage A resume checkpoint must have kind 'stage_a_periodic'")
        source_contract = resume_payload.get("experiment_metadata", {}).get(
            "stage_a_resume_contract"
        )
        if isinstance(source_contract, dict):
            # Checkpoints predating selective views used full copies implicitly.
            source_contract = {"augmentation_copy_mode": "full", **source_contract}
        if to_jsonable(source_contract) != to_jsonable(resume_contract):
            raise ValueError("Stage A resume checkpoint contract does not match current run")
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        if projector is not None and "projector_state_dict" in resume_payload:
            projector.load_state_dict(resume_payload["projector_state_dict"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scaler.load_state_dict(resume_payload.get("grad_scaler_state_dict", {}))
        history = [dict(row) for row in resume_payload.get("history", [])]
        completed_steps = int(resume_payload.get("completed_steps", 0))
        start_epoch = int(resume_payload["epoch"])
        restore_rng_state(resume_payload.get("rng_state", {}))
        if start_epoch < 0 or start_epoch > int(max(0, epochs)):
            raise ValueError(f"invalid resumed Stage A epoch: {start_epoch}")
        print(f"[{exp_tag}] resumed Stage A from epoch {start_epoch}/{epochs}")
    session_start_completed_steps = completed_steps
    loader_wait_started_at = time.perf_counter()

    for epoch in range(start_epoch, int(max(0, epochs))):
        epoch_started_at = time.perf_counter()
        epoch_batch_seconds: List[float] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        effective_tcp_anchor_weight = tcp_anchor_effective_weight(
            tcp_anchor_weight,
            epoch + 1,
            start_epoch=tcp_anchor_start_epoch,
            warmup_epochs=tcp_anchor_warmup_epochs,
        )
        set_loader_epoch(train_loader, epoch)
        model.train()
        running_losses = torch.zeros(7, device=device, dtype=torch.float64)
        running_tcp_anchor_stats: Dict[str, float] = {}
        running_tcp_anchor_samples: Dict[str, Dict[str, List[float]]] = {}
        tcp_anchor_stat_steps = 0
        running_layer_valid_flows = 0
        running_layer_skipped_batches = 0
        running_pair_valid_flow_evaluations = 0
        running_pair_skipped_batch_evaluations = 0
        running_pair_stats = {
            str(pair_cfg["name"]): {
                "loss": 0.0,
                "weighted_loss": 0.0,
                "valid_flows": 0,
                "skipped_batches": 0,
                "shared_packets": 0,
                "effective_weight": 0.0,
            }
            for pair_cfg in resolved_layer_pairs
        }
        running_pair_device_stats = torch.zeros(
            (len(resolved_layer_pairs), 5),
            device=device,
            dtype=torch.float64,
        )
        running_gradient_norms: Dict[str, float] = {}
        running_objective_gradient_metrics: Dict[str, float] = {}
        objective_gradient_diagnostic_steps = 0
        steps = 0
        optimizer_updates = 0
        accumulated_flows = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_index, batch in enumerate(
            tqdm(train_loader, desc=f"[{exp_tag}] SSL-A epoch {epoch+1}/{epochs}", leave=True)
        ):
            batch_started_at = time.perf_counter()
            loader_wait_seconds = batch_started_at - loader_wait_started_at
            cuda_timer.begin(
                completed_steps - session_start_completed_steps,
                loader_wait_seconds,
            )
            # Clear the previous step's gradients before allocating this
            # step's activations. Keeping them through both forwards can push
            # Full PTT over dedicated VRAM under Windows WDDM.
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
            cuda_timer.mark("h2d")
            batch_core = {k: v for k, v in batch.items() if k != "__indices__"}
            flow_ids = batch_core.get("flow_ids", None)
            if flow_ids is None:
                raise RuntimeError("flow_ids missing in batch")
            unique_flow_ids, inverse_flow_index = torch.unique(flow_ids, sorted=False, return_inverse=True)
            num_flows = int(unique_flow_ids.numel())
            if num_flows <= 1:
                del batch, batch_core, flow_ids, unique_flow_ids, inverse_flow_index
                loader_wait_started_at = time.perf_counter()
                continue
            ssl_loss_metadata = {
                key: batch_core[key]
                for key in (
                    "flow_ids",
                    "packet_positions",
                    "expert_presence_mask",
                    "expert_presence_names",
                )
                if key in batch_core
            }
            view1, _ = apply_node_feature_mask(
                batch_core,
                mask_ratio=mask_ratio,
                sink_name="__VIRTUAL_SINK__",
                mask_semantics=ssl_mask_semantics,
                copy_mode=augmentation_copy_mode,
            )
            view2, _ = apply_node_feature_mask(
                batch_core,
                mask_ratio=mask_ratio,
                sink_name="__VIRTUAL_SINK__",
                mask_semantics=ssl_mask_semantics,
                copy_mode=augmentation_copy_mode,
            )
            if enable_sink_edge_drop:
                view1 = apply_sink_edge_dropout(view1, sink_meta=sink_meta, p_drop=sink_drop_prob, copy_mode=augmentation_copy_mode)
                view2 = apply_sink_edge_dropout(view2, sink_meta=sink_meta, p_drop=sink_drop_prob, copy_mode=augmentation_copy_mode)
            packed_views = None
            split_at = 0
            cuda_timer.mark("augmentation")

            collect_anchor_telemetry = bool(enable_tcp_anchor_telemetry) and (
                (epoch + 1) % int(telemetry_every_n_epochs) == 0
                and batch_index < int(telemetry_batches_per_epoch)
            )
            tcp_anchor_enabled = tcp_anchor_objective_enabled or collect_anchor_telemetry
            packed_z = None
            packed_exp = None
            packed_moe = None
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=autocast_dtype)
                if device.type == "cuda" and training_precision != "fp32"
                else nullcontext()
            )
            with autocast_context:
                if concat_two_ssl_views:
                    packed_views, split_at = concat_ssl_views(
                        view1, view2, sink_meta
                    )
                    if tcp_anchor_enabled:
                        try:
                            _, _, packed_z, packed_exp, packed_moe = model(
                                packed_views,
                                return_packet_repr=True,
                                return_expert_embeddings=True,
                                return_moe_details=True,
                            )
                        except TypeError as exc:
                            raise RuntimeError(
                                "TCP-anchor regularization requires a model that supports "
                                "return_moe_details (SparseHierarchicalMoE)"
                            ) from exc
                        moe1 = {
                            **packed_moe,
                            "expert_embeddings": {
                                name: value[:split_at]
                                for name, value in packed_moe["expert_embeddings"].items()
                            },
                            "total_sparse_mask": packed_moe["total_sparse_mask"][:split_at],
                        }
                        moe2 = {
                            **packed_moe,
                            "expert_embeddings": {
                                name: value[split_at:]
                                for name, value in packed_moe["expert_embeddings"].items()
                            },
                            "total_sparse_mask": packed_moe["total_sparse_mask"][split_at:],
                        }
                    else:
                        _, _, packed_z, packed_exp = model(
                            packed_views,
                            return_packet_repr=True,
                            return_expert_embeddings=True,
                        )
                        moe1 = None
                        moe2 = None
                    z1_pkt, z2_pkt = packed_z[:split_at], packed_z[split_at:]
                    exp1 = {name: value[:split_at] for name, value in packed_exp.items()}
                    exp2 = {name: value[split_at:] for name, value in packed_exp.items()}
                elif tcp_anchor_enabled:
                    try:
                        _, _, z1_pkt, exp1, moe1 = model(
                            view1,
                            return_packet_repr=True,
                            return_expert_embeddings=True,
                            return_moe_details=True,
                        )
                        _, _, z2_pkt, exp2, moe2 = model(
                            view2,
                            return_packet_repr=True,
                            return_expert_embeddings=True,
                            return_moe_details=True,
                        )
                    except TypeError as exc:
                        raise RuntimeError(
                            "TCP-anchor regularization requires a model that supports "
                            "return_moe_details (SparseHierarchicalMoE)"
                        ) from exc
                else:
                    _, _, z1_pkt, exp1 = model(view1, return_packet_repr=True, return_expert_embeddings=True)
                    _, _, z2_pkt, exp2 = model(view2, return_packet_repr=True, return_expert_embeddings=True)
                    moe1 = None
                    moe2 = None
            loss_emb = torch.zeros((), device=z1_pkt.device, dtype=z1_pkt.dtype)
            teacher_in = None
            texp1 = None
            if teacher_model is not None and lambda_emb > 0.0:
                if teacher_collate_fn is not None and "__indices__" in batch:
                    idx_tensor = batch["__indices__"]
                    idx_list = [int(x) for x in idx_tensor.detach().cpu().tolist()]
                    teacher_in = teacher_collate_fn(idx_list)
                    teacher_in = move_batch_to_device(teacher_in, device)
                else:
                    teacher_in = view1
                teacher_in = maybe_drop_fields_from_batch(teacher_in, drop_field_names=drop_field_names)
                with torch.no_grad():
                    _, _, _, texp1 = teacher_model(teacher_in, return_packet_repr=True, return_expert_embeddings=True)
                loss_emb = embedding_distill_loss_mse(exp1, texp1, projector=projector)
            cuda_timer.mark("forward")

            # All graph containers have served their purpose after the student
            # and optional teacher forwards.  Keep only the small packet-level
            # metadata needed by the SSL objectives so Python references do not
            # extend the lifetime of every source/view graph through backward.
            del batch, batch_core, view1, view2, packed_views, teacher_in, texp1

            z1_flow = aggregate_packet_repr_by_flow(z1_pkt.float(), inverse_flow_index, num_flows, pool_mode=flow_pool_mode)
            z2_flow = aggregate_packet_repr_by_flow(z2_pkt.float(), inverse_flow_index, num_flows, pool_mode=flow_pool_mode)
            exp1_loss = {name: value.float() for name, value in exp1.items()}
            exp2_loss = {name: value.float() for name, value in exp2.items()}

            loss_inst = nt_xent_loss(z1_flow, z2_flow, temperature=temperature)
            # The legacy aggregate fields retain the first (primary) pair's
            # semantics.  Separate evaluation counters may sum across pairs,
            # but must not be presented as a unique flow count.
            pair_losses: List[torch.Tensor] = []
            weighted_pair_losses: List[torch.Tensor] = []
            pair_loss: Optional[torch.Tensor] = None
            if not enable_layer_consistency or layer_consistency_mode == "off":
                loss_layer = torch.zeros_like(loss_inst)
            else:
                for pair_index, pair_cfg in enumerate(resolved_layer_pairs):
                    pair = tuple(pair_cfg["experts"])
                    effective_pair_weight = layer_pair_effective_weight(
                        pair_cfg,
                        epoch + 1,
                    )
                    if layer_consistency_mode == "packet_legacy":
                        if str(pair_cfg["loss_mode"]) != "flow_nt_xent":
                            raise ValueError(
                                "packet_legacy only supports flow_nt_xent pair loss"
                            )
                        pair_loss = layer_consistency_loss(
                            exp1_loss,
                            exp2_loss,
                            pair=pair,
                            temperature=temperature,
                        )
                        pair_stats = {"valid_flows": 0, "skipped": 0}
                    else:
                        pair_loss, pair_stats = flow_presence_layer_consistency_loss(
                            exp1_loss,
                            exp2_loss,
                            ssl_loss_metadata,
                            inverse_flow_index,
                            num_flows,
                            pair=pair,
                            temperature=temperature,
                            pool_mode=flow_pool_mode,
                            min_valid_flows=int(pair_cfg["min_valid_flows"]),
                            presence_scope=str(pair_cfg["presence_scope"]),
                            loss_mode=str(pair_cfg["loss_mode"]),
                        )
                    pair_losses.append(pair_loss)
                    weighted_pair_losses.append(effective_pair_weight * pair_loss)
                    valid_flow_stat = torch.as_tensor(
                        pair_stats["valid_flows"], device=device, dtype=torch.float64
                    ).detach()
                    skipped_stat = torch.as_tensor(
                        pair_stats["skipped"], device=device, dtype=torch.float64
                    ).detach()
                    shared_packet_stat = torch.as_tensor(
                        pair_stats.get("shared_packets", 0), device=device, dtype=torch.float64
                    ).detach()
                    running_pair_device_stats[pair_index] += torch.stack(
                        [
                            pair_loss.detach().to(dtype=torch.float64),
                            (effective_pair_weight * pair_loss.detach()).to(dtype=torch.float64),
                            valid_flow_stat,
                            skipped_stat,
                            shared_packet_stat,
                        ]
                    )
                loss_layer = (
                    torch.stack(pair_losses).sum()
                    if pair_losses
                    else torch.zeros_like(loss_inst)
                )
            weighted_layer_loss = (
                torch.stack(weighted_pair_losses).sum()
                if weighted_pair_losses
                else torch.zeros_like(loss_inst)
            )
            loss_tcp_anchor = torch.zeros_like(loss_inst)
            anchor_stats: Dict[str, Any] = {}
            anchor1 = None
            anchor2 = None
            stats1: Dict[str, Any] = {}
            stats2: Dict[str, Any] = {}
            if tcp_anchor_enabled:
                anchor1, stats1 = tcp_anchor_influence_loss(
                    model,
                    moe1,
                    ssl_loss_metadata,
                    packets_per_flow=tcp_anchor_packets_per_flow,
                    position_bin_edges=tcp_anchor_position_bin_edges,
                    record_budgets=tcp_anchor_record_budgets,
                    handshake_budgets=tcp_anchor_handshake_budgets,
                    total_budgets=tcp_anchor_total_budgets,
                    total_weight=tcp_anchor_total_weight,
                    loss_mode=tcp_anchor_loss_mode,
                    collect_detailed_telemetry=(
                        collect_anchor_telemetry
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                    return_ratio_samples=(
                        collect_anchor_telemetry
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                )
                anchor2, stats2 = tcp_anchor_influence_loss(
                    model,
                    moe2,
                    ssl_loss_metadata,
                    packets_per_flow=tcp_anchor_packets_per_flow,
                    position_bin_edges=tcp_anchor_position_bin_edges,
                    record_budgets=tcp_anchor_record_budgets,
                    handshake_budgets=tcp_anchor_handshake_budgets,
                    total_budgets=tcp_anchor_total_budgets,
                    total_weight=tcp_anchor_total_weight,
                    loss_mode=tcp_anchor_loss_mode,
                    collect_detailed_telemetry=(
                        collect_anchor_telemetry
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                    return_ratio_samples=(
                        collect_anchor_telemetry
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                )
                loss_tcp_anchor = 0.5 * (anchor1 + anchor2)
                if collect_anchor_telemetry:
                    _accumulate_tcp_anchor_samples(
                        running_tcp_anchor_samples,
                        stats1.pop("ratio_samples", {}),
                    )
                    _accumulate_tcp_anchor_samples(
                        running_tcp_anchor_samples,
                        stats2.pop("ratio_samples", {}),
                    )
                for metric_name in set(stats1) | set(stats2):
                    left = float(stats1.get(metric_name, 0.0))
                    right = float(stats2.get(metric_name, 0.0))
                    anchor_stats[metric_name] = 0.5 * (left + right)
            weighted_tcp_anchor_loss = effective_tcp_anchor_weight * loss_tcp_anchor
            loss = (
                lambda_inst * loss_inst
                + weighted_layer_loss
                + float(lambda_emb) * loss_emb
                + weighted_tcp_anchor_loss
            )
            cuda_timer.mark("loss")

            should_diagnose_objectives = (
                enable_diagnostics
                and int(gradient_diagnostics_batches) > 0
                and (epoch + 1) % int(gradient_diagnostics_every_n_epochs) == 0
                and batch_index < int(gradient_diagnostics_batches)
            )
            weighted_objectives = None
            if should_diagnose_objectives:
                weighted_objectives: Dict[str, torch.Tensor] = {
                    "instance": float(lambda_inst) * loss_inst,
                }
                for pair_cfg, weighted_pair_loss in zip(
                    resolved_layer_pairs,
                    weighted_pair_losses,
                ):
                    weighted_objectives[str(pair_cfg["name"])] = weighted_pair_loss
                if float(lambda_emb) > 0.0:
                    weighted_objectives["embedding"] = float(lambda_emb) * loss_emb
                if effective_tcp_anchor_weight > 0.0:
                    weighted_objectives["tcp_anchor"] = weighted_tcp_anchor_loss
                for metric_name, metric_value in objective_gradient_interactions(
                    model,
                    weighted_objectives,
                ).items():
                    running_objective_gradient_metrics[metric_name] = (
                        running_objective_gradient_metrics.get(metric_name, 0.0)
                        + float(metric_value)
                    )
                objective_gradient_diagnostic_steps += 1

            scaler.scale(loss * float(num_flows)).backward()
            cuda_timer.mark("backward")
            accumulated_flows += int(num_flows)
            end_of_window = (
                ((batch_index + 1) % int(gradient_accumulation_steps) == 0)
                or (batch_index + 1 == len(train_loader))
            )
            if end_of_window:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                inverse_flow_scale = 1.0 / float(max(1, accumulated_flows))
                for parameter in params:
                    if parameter.grad is not None:
                        parameter.grad.mul_(inverse_flow_scale)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if enable_diagnostics:
                    for group, value in gradient_norms_by_group(model).items():
                        running_gradient_norms[group] = running_gradient_norms.get(group, 0.0) + value
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accumulated_flows = 0
                optimizer_updates += 1
            cuda_timer.mark("optimizer")

            running_losses += torch.stack(
                [
                    loss_inst.detach(),
                    loss_layer.detach(),
                    weighted_layer_loss.detach(),
                    loss_tcp_anchor.detach(),
                    weighted_tcp_anchor_loss.detach(),
                    loss.detach(),
                    loss_emb.detach(),
                ]
            ).to(dtype=torch.float64)
            if tcp_anchor_enabled:
                for metric_name, metric_value in anchor_stats.items():
                    running_tcp_anchor_stats[metric_name] = (
                        running_tcp_anchor_stats.get(metric_name, 0.0)
                        + float(metric_value)
                    )
                tcp_anchor_stat_steps += 1
            steps += 1
            completed_steps += 1
            cuda_timer.finish(packets=int(flow_ids.numel()), flows=num_flows)
            pair_losses.clear()
            weighted_pair_losses.clear()
            pair_loss = None
            del (
                flow_ids,
                unique_flow_ids,
                inverse_flow_index,
                ssl_loss_metadata,
                z1_pkt,
                z2_pkt,
                exp1,
                exp2,
                exp1_loss,
                exp2_loss,
                moe1,
                moe2,
                z1_flow,
                z2_flow,
                loss_inst,
                loss_layer,
                weighted_layer_loss,
                loss_tcp_anchor,
                weighted_tcp_anchor_loss,
                anchor1,
                anchor2,
                stats1,
                stats2,
                anchor_stats,
                loss_emb,
                loss,
                packed_z,
                packed_exp,
                packed_moe,
                weighted_objectives,
            )

            batch_seconds = float(time.perf_counter() - batch_started_at)
            previous_batch_seconds = epoch_batch_seconds[-128:]
            epoch_batch_seconds.append(batch_seconds)
            if memory_guard_enabled and device.type == "cuda":
                allocated_bytes = int(torch.cuda.memory_allocated(device))
                reserved_bytes = int(torch.cuda.memory_reserved(device))
                total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
                guard_reason = stage_a_memory_guard_reason(
                    allocated_bytes=allocated_bytes,
                    reserved_bytes=reserved_bytes,
                    total_bytes=total_bytes,
                    batch_seconds=batch_seconds,
                    previous_batch_seconds=previous_batch_seconds,
                    reserved_limit_ratio=float(reserved_memory_limit_ratio),
                    allocated_limit_ratio=float(allocated_memory_limit_ratio),
                    completed_steps=completed_steps,
                    growth_warmup_steps=int(memory_growth_warmup_steps),
                    growth_window_steps=int(memory_growth_window_steps),
                    allocated_history=allocated_step_history,
                    reserved_history=reserved_step_history,
                    max_allocated_growth_bytes=int(max_allocated_growth_bytes),
                    max_reserved_growth_bytes=int(max_reserved_growth_bytes),
                    batch_stall_factor=float(batch_stall_factor),
                    minimum_stall_seconds=float(minimum_stall_seconds),
                )
                allocated_step_history.append(allocated_bytes)
                reserved_step_history.append(reserved_bytes)
                if guard_reason is not None:
                    failure_dir = periodic_checkpoint_dir or (
                        last_ckpt_path.parent if last_ckpt_path is not None else Path.cwd()
                    )
                    failure_path = failure_dir / "stage_a_guard_failure.json"
                    last_complete = periodic_paths[-1] if periodic_paths else None
                    write_json_atomically(
                        failure_path,
                        {
                            "reason": guard_reason,
                            "epoch": epoch + 1,
                            "batch_index": batch_index,
                            "completed_steps": completed_steps,
                            "allocated_bytes": allocated_bytes,
                            "reserved_bytes": reserved_bytes,
                            "last_complete_checkpoint": (
                                str(last_complete.resolve()) if last_complete else None
                            ),
                            "timestamp": time.time(),
                        },
                    )
                    raise RuntimeError(f"{guard_reason}; report={failure_path}")
            if (
                effective_heartbeat_path is not None
                and int(heartbeat_every_n_steps) > 0
                and completed_steps % int(heartbeat_every_n_steps) == 0
            ):
                write_json_atomically(
                    effective_heartbeat_path,
                    {
                        "epoch": epoch + 1,
                        "batch_index": batch_index,
                        "completed_steps": completed_steps,
                        "timestamp": time.time(),
                        "allocated_bytes": (
                            int(torch.cuda.memory_allocated(device))
                            if device.type == "cuda"
                            else 0
                        ),
                        "reserved_bytes": (
                            int(torch.cuda.memory_reserved(device))
                            if device.type == "cuda"
                            else 0
                        ),
                    },
                )
            loader_wait_started_at = time.perf_counter()

        epoch_device_totals = torch.cat(
            [running_losses, running_pair_device_stats.reshape(-1)]
        ).detach().cpu().tolist()
        (
            running_inst,
            running_layer,
            running_weighted_layer,
            running_tcp_anchor,
            running_weighted_tcp_anchor,
            running_total,
            running_emb,
        ) = [float(value) for value in epoch_device_totals[:7]]
        pair_device_totals = epoch_device_totals[7:]
        if resolved_layer_pairs:
            running_layer_valid_flows = int(pair_device_totals[2])
            running_layer_skipped_batches = int(pair_device_totals[3])
            running_pair_valid_flow_evaluations = int(
                sum(pair_device_totals[index + 2] for index in range(0, len(pair_device_totals), 5))
            )
            running_pair_skipped_batch_evaluations = int(
                sum(pair_device_totals[index + 3] for index in range(0, len(pair_device_totals), 5))
            )
        rec: Dict[str, float] = {
            "epoch": float(epoch + 1),
            "ssl_loss": running_total / max(1, steps),
            "inst_loss": running_inst / max(1, steps),
            "layer_loss": running_layer / max(1, steps),
            "emb_loss": running_emb / max(1, steps),
            "weighted_inst_loss": float(lambda_inst) * running_inst / max(1, steps),
            "weighted_layer_loss": running_weighted_layer / max(1, steps),
            "tcp_anchor_loss": running_tcp_anchor / max(1, steps),
            "weighted_tcp_anchor_loss": running_weighted_tcp_anchor / max(1, steps),
            "tcp_anchor_effective_weight": effective_tcp_anchor_weight,
            "weighted_emb_loss": float(lambda_emb) * running_emb / max(1, steps),
            "layer_valid_flows": float(running_layer_valid_flows),
            "layer_skipped_batches": float(running_layer_skipped_batches),
            "layer_pair_valid_flow_evaluations": float(running_pair_valid_flow_evaluations),
            "layer_pair_skipped_batch_evaluations": float(running_pair_skipped_batch_evaluations),
            "optimizer_updates": float(optimizer_updates),
        }
        for metric_name, total_value in running_tcp_anchor_stats.items():
            rec[f"tcp_anchor_{metric_name}"] = float(total_value) / max(
                1, tcp_anchor_stat_steps
            )
        _write_tcp_anchor_epoch_quantiles(rec, running_tcp_anchor_samples)
        for pair_index, (pair_name, pair_stats) in enumerate(running_pair_stats.items()):
            device_offset = pair_index * 5
            pair_stats["loss"] = float(pair_device_totals[device_offset])
            pair_stats["weighted_loss"] = float(pair_device_totals[device_offset + 1])
            pair_stats["valid_flows"] = int(pair_device_totals[device_offset + 2])
            pair_stats["skipped_batches"] = int(pair_device_totals[device_offset + 3])
            pair_stats["shared_packets"] = int(pair_device_totals[device_offset + 4])
            pair_stats["effective_weight"] = layer_pair_effective_weight(
                resolved_layer_pairs[pair_index], epoch + 1
            ) * steps
            prefix = f"layer_pair_{pair_name}"
            rec[f"{prefix}_loss"] = float(pair_stats["loss"]) / max(1, steps)
            rec[f"{prefix}_weighted_loss"] = float(pair_stats["weighted_loss"]) / max(1, steps)
            rec[f"{prefix}_valid_flows"] = float(pair_stats["valid_flows"])
            rec[f"{prefix}_skipped_batches"] = float(pair_stats["skipped_batches"])
            rec[f"{prefix}_shared_packets"] = float(pair_stats["shared_packets"])
            rec[f"{prefix}_effective_weight"] = float(
                pair_stats["effective_weight"]
            ) / max(1, steps)
        if enable_diagnostics:
            for group, total_norm in running_gradient_norms.items():
                rec[f"gradient_norm_{group}"] = float(total_norm) / max(1, steps)
            rec["objective_gradient_diagnostic_steps"] = float(
                objective_gradient_diagnostic_steps
            )
            for metric_name, total_value in running_objective_gradient_metrics.items():
                safe_name = metric_name.replace("::", "__")
                averaged_value = float(total_value) / max(
                    1,
                    objective_gradient_diagnostic_steps,
                )
                rec[f"diagnostic_{safe_name}"] = averaged_value
                if (
                    metric_name.startswith("gradient_norm_ratio::")
                    and metric_name.endswith("::instance::all")
                    and averaged_value > 0.2
                ):
                    objective_name = metric_name.split("::")[1]
                    objective_gradient_warnings.append(
                        {
                            "epoch": int(epoch + 1),
                            "type": "auxiliary_gradient_ratio_exceeded",
                            "objective": objective_name,
                            "group": "all",
                            "observed_ratio": averaged_value,
                            "threshold": 0.2,
                        }
                    )
        should_eval = (
            selection_policy == "legacy_val_f1"
            and
            val_loader is not None
            and (((epoch + 1) % max(1, int(eval_every_n_epochs)) == 0) or (epoch + 1 == int(max(1, epochs))))
        )
        if should_eval:
            val_metrics = evaluate_flow(
                model, val_loader, device, num_classes, exp_tag=exp_tag, drop_field_names=drop_field_names
            )
            rec["val_f1_macro"] = float(val_metrics["f1_macro"])
            rec["val_acc"] = float(val_metrics["accuracy"])
            if rec["val_f1_macro"] > best_val_f1:
                best_val_f1 = rec["val_f1_macro"]
                best_epoch = int(epoch + 1)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if projector is not None:
                    best_projector_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
                if best_ckpt_path is not None:
                    payload = build_checkpoint_payload(
                        model=model,
                        projector=projector,
                        checkpoint_metadata=effective_metadata,
                        epoch=best_epoch,
                        best_val_f1_macro=best_val_f1,
                        checkpoint_kind="best",
                    )
                    torch.save(payload, best_ckpt_path)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            cuda_allocated_before_cleanup = int(torch.cuda.memory_allocated(device))
            cuda_reserved_before_cleanup = int(torch.cuda.memory_reserved(device))
            cuda_peak_allocated_epoch = int(torch.cuda.max_memory_allocated(device))
            cuda_peak_reserved_epoch = int(torch.cuda.max_memory_reserved(device))
            global_cuda_peak_allocated = max(
                global_cuda_peak_allocated,
                cuda_peak_allocated_epoch,
            )
            global_cuda_peak_reserved = max(
                global_cuda_peak_reserved,
                cuda_peak_reserved_epoch,
            )
        else:
            cuda_allocated_before_cleanup = 0
            cuda_reserved_before_cleanup = 0
            cuda_peak_allocated_epoch = 0
            cuda_peak_reserved_epoch = 0

        epoch_seconds = float(time.perf_counter() - epoch_started_at)
        batch_array = np.asarray(epoch_batch_seconds, dtype=np.float64)
        rec.update(
            {
                "epoch_seconds": epoch_seconds,
                "steps_per_second": float(steps / epoch_seconds) if epoch_seconds > 0 else 0.0,
                "batch_seconds_p50": float(np.percentile(batch_array, 50)) if batch_array.size else 0.0,
                "batch_seconds_p95": float(np.percentile(batch_array, 95)) if batch_array.size else 0.0,
                "batch_seconds_max": float(batch_array.max()) if batch_array.size else 0.0,
                "cuda_allocated_before_cleanup_bytes": float(cuda_allocated_before_cleanup),
                "cuda_reserved_before_cleanup_bytes": float(cuda_reserved_before_cleanup),
                "cuda_peak_allocated_epoch_bytes": float(cuda_peak_allocated_epoch),
                "cuda_peak_reserved_epoch_bytes": float(cuda_peak_reserved_epoch),
            }
        )

        should_empty_cache = (
            device.type == "cuda"
            and int(empty_cache_every_n_epochs) > 0
            and (epoch + 1) % int(empty_cache_every_n_epochs) == 0
        )
        if should_empty_cache:
            gc.collect()
            torch.cuda.empty_cache()
        if device.type == "cuda":
            rec["cuda_allocated_after_cleanup_bytes"] = float(
                torch.cuda.memory_allocated(device)
            )
            rec["cuda_reserved_after_cleanup_bytes"] = float(
                torch.cuda.memory_reserved(device)
            )
            cleanup_reserved_history.append(
                int(rec["cuda_reserved_after_cleanup_bytes"])
            )
            cleanup_reason = None
            if (
                memory_guard_enabled
                and int(post_cleanup_reserved_limit_bytes) > 0
                and cleanup_reserved_history[-1]
                > int(post_cleanup_reserved_limit_bytes)
            ):
                cleanup_reason = (
                    "Stage A post-cleanup reserved-memory guard triggered: "
                    f"{cleanup_reserved_history[-1]} bytes > "
                    f"{int(post_cleanup_reserved_limit_bytes)} bytes"
                )
            if memory_guard_enabled and len(cleanup_reserved_history) >= 3:
                recent_cleanup = cleanup_reserved_history[-3:]
                cleanup_growth = recent_cleanup[-1] - recent_cleanup[0]
                if (
                    recent_cleanup[0] < recent_cleanup[1] < recent_cleanup[2]
                    and cleanup_growth > int(max_allocated_growth_bytes)
                ):
                    cleanup_reason = (
                        "Stage A post-cleanup reserved-memory growth guard triggered: "
                        f"three-epoch growth={cleanup_growth} bytes"
                    )
            if cleanup_reason is not None:
                failure_dir = periodic_checkpoint_dir or (
                    last_ckpt_path.parent if last_ckpt_path is not None else Path.cwd()
                )
                failure_path = failure_dir / "stage_a_guard_failure.json"
                write_json_atomically(
                    failure_path,
                    {
                        "reason": cleanup_reason,
                        "epoch": epoch + 1,
                        "completed_steps": completed_steps,
                        "cleanup_reserved_history": cleanup_reserved_history,
                        "last_complete_checkpoint": (
                            str(periodic_paths[-1].resolve()) if periodic_paths else None
                        ),
                        "timestamp": time.time(),
                    },
                )
                raise RuntimeError(f"{cleanup_reason}; report={failure_path}")
        else:
            rec["cuda_allocated_after_cleanup_bytes"] = 0.0
            rec["cuda_reserved_after_cleanup_bytes"] = 0.0
        history.append(rec)

        if int(checkpoint_every_n_epochs) > 0 and (
            (epoch + 1) % int(checkpoint_every_n_epochs) == 0
        ):
            checkpoint_dir = periodic_checkpoint_dir or (
                last_ckpt_path.parent if last_ckpt_path is not None else Path.cwd()
            )
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_prefix = (
                last_ckpt_path.stem.removeprefix("last_")
                if last_ckpt_path is not None
                else "stage_a"
            )
            periodic_path = checkpoint_dir / (
                f"{checkpoint_prefix}_periodic_epoch_{epoch + 1:04d}.pth"
            )
            torch.save(
                build_stage_a_training_checkpoint(
                    model=model,
                    projector=projector,
                    optimizer=optimizer,
                    scaler=scaler,
                    checkpoint_metadata=effective_metadata,
                    epoch=epoch + 1,
                    history=history,
                    completed_steps=completed_steps,
                    checkpoint_kind="stage_a_periodic",
                ),
                periodic_path,
            )
            periodic_paths = sorted(
                checkpoint_dir.glob(f"{checkpoint_prefix}_periodic_epoch_*.pth")
            )
            while len(periodic_paths) > int(keep_recent_checkpoints):
                stale_path = periodic_paths.pop(0)
                if stale_path.is_file():
                    stale_path.unlink()

        print(
            f"[{exp_tag}] epoch {epoch + 1}: "
            f"{rec['steps_per_second']:.3f} step/s, "
            f"batch p95={rec['batch_seconds_p95']:.3f}s, "
            f"CUDA reserved={cuda_reserved_before_cleanup / (1024 ** 3):.3f} GiB "
            f"-> {rec['cuda_reserved_after_cleanup_bytes'] / (1024 ** 3):.3f} GiB"
        )

    if last_ckpt_path is not None:
        payload = build_checkpoint_payload(
            model=model,
            projector=projector,
            checkpoint_metadata=effective_metadata,
            epoch=int(max(0, epochs)),
            best_val_f1_macro=float(best_val_f1) if best_val_f1 >= 0 else None,
            checkpoint_kind="last",
        )
        torch.save(payload, last_ckpt_path)

    selected_epoch: Optional[int]
    selected_metric_name: str
    selected_metric_value: Optional[float]
    if selection_policy == "fixed_last":
        selected_epoch = int(max(0, epochs))
        selected_metric_name = "fixed_epoch"
        selected_metric_value = float(selected_epoch)
    else:
        selected_epoch = best_epoch
        selected_metric_name = "val_f1_macro"
        selected_metric_value = float(best_val_f1) if best_val_f1 >= 0 else None

    if selection_policy == "legacy_val_f1" and best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if projector is not None and best_projector_state is not None:
            projector.load_state_dict(best_projector_state, strict=True)

    if selected_epoch is None:
        raise RuntimeError(
            "Stage A did not produce a selectable checkpoint; "
            f"policy={selection_policy!r}, epochs={epochs}, val_loader={val_loader is not None}"
        )

    selected_payload = build_checkpoint_payload(
        model=model,
        projector=projector,
        checkpoint_metadata=effective_metadata,
        epoch=selected_epoch,
        best_val_f1_macro=(
            float(best_val_f1)
            if selection_policy == "legacy_val_f1" and best_val_f1 >= 0
            else None
        ),
        checkpoint_kind="selected",
    )
    selected_state_hash = state_dict_sha256(selected_payload["model_state_dict"])
    selected_reload_state_hash = state_dict_sha256(model.state_dict())
    if selected_ckpt_path is not None:
        torch.save(selected_payload, selected_ckpt_path)
        selected_obj = torch.load(
            selected_ckpt_path,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(selected_obj["model_state_dict"], strict=True)
        if projector is not None and "projector_state_dict" in selected_obj:
            projector.load_state_dict(selected_obj["projector_state_dict"], strict=True)
        selected_reload_state_hash = state_dict_sha256(model.state_dict())

    # Preserve the historical artifact path for downstream callers, but its
    # metadata now states the actual selection policy instead of implying that
    # a random, untrained classifier selected the state.
    if selection_policy == "fixed_last" and best_ckpt_path is not None:
        torch.save(selected_payload, best_ckpt_path)

    selected_fingerprint = (
        file_fingerprint(selected_ckpt_path)
        if selected_ckpt_path is not None and selected_ckpt_path.is_file()
        else None
    )
    selection_audit = {
        "selection_policy": selection_policy,
        "ssl_objective_version": str(ssl_objective_version),
        "layer_consistency_mode": layer_consistency_mode,
        "stage_a_layer_pairs": resolved_layer_pairs,
        "ssl_mask_semantics": ssl_mask_semantics,
        "tcp_anchor_regularization": effective_metadata["tcp_anchor_regularization"],
        "selected_epoch": selected_epoch,
        "selected_metric_name": selected_metric_name,
        "selected_metric_value": selected_metric_value,
        "classification_validation_used": selection_policy == "legacy_val_f1",
        "optimizer": {
            "name": "AdamW",
            "state_source": "fresh",
            "trainable_parameter_count": int(
                sum(parameter.numel() for parameter in params if parameter.requires_grad)
            ),
            "model_trainable_parameter_groups": trainable_parameter_counts_by_group(model),
        },
        "selected_state_dict_sha256": selected_state_hash,
        "selected_reload_state_dict_sha256": selected_reload_state_hash,
        "selected_reload_state_verified": selected_state_hash == selected_reload_state_hash,
        "objective_gradient_warnings": objective_gradient_warnings,
        "selected_checkpoint": selected_fingerprint,
        "last_checkpoint": (
            file_fingerprint(last_ckpt_path)
            if last_ckpt_path is not None and last_ckpt_path.is_file()
            else None
        ),
    }
    if selection_audit_path is not None:
        selection_audit_path.write_text(
            json.dumps(to_jsonable(selection_audit), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = float(time.perf_counter() - stage_started_at)
    cuda_peak_allocated = global_cuda_peak_allocated if device.type == "cuda" else None
    cuda_peak_reserved = global_cuda_peak_reserved if device.type == "cuda" else None
    session_completed_steps = completed_steps - session_start_completed_steps
    session_completed_epochs = max(0, int(epochs) - start_epoch)
    cuda_timing = cuda_timer.finalize()
    return {
        "history": history,
        "stage_a_layer_pairs": resolved_layer_pairs,
        "selection_policy": selection_policy,
        "ssl_objective_version": str(ssl_objective_version),
        "selected_epoch": selected_epoch,
        "selected_metric_name": selected_metric_name,
        "selected_metric_value": selected_metric_value,
        "selection_audit": selection_audit,
        "objective_gradient_warnings": objective_gradient_warnings,
        "best_epoch": selected_epoch,
        "best_val_f1_macro": (
            float(best_val_f1)
            if selection_policy == "legacy_val_f1" and best_val_f1 >= 0
            else None
        ),
        "cuda_peak_allocated_bytes": cuda_peak_allocated,
        "cuda_peak_reserved_bytes": cuda_peak_reserved,
        "elapsed_seconds": elapsed_seconds,
        "completed_steps": int(completed_steps),
        "resumed_from_epoch": int(start_epoch),
        "steps_per_second": float(session_completed_steps / elapsed_seconds) if elapsed_seconds > 0 else None,
        "training_precision": training_precision,
        "optimizer_impl": str(optimizer_impl),
        "concat_two_ssl_views": bool(concat_two_ssl_views),
        "augmentation_copy_mode": augmentation_copy_mode,
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "mean_epoch_seconds": float(elapsed_seconds / max(1, session_completed_epochs)),
        "tcp_anchor_regularization": effective_metadata["tcp_anchor_regularization"],
        "cuda_timing": cuda_timing,
    }


def load_data_quality_preflight(
    audit_path: Optional[Path],
    *,
    required: bool,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if audit_path is None or not audit_path.is_file():
        if required:
            raise FileNotFoundError(f"required data-quality audit is missing: {audit_path}")
        return None, file_fingerprint(audit_path)
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if required and not bool(payload.get("all_gates_pass")):
        failed = [name for name, passed in payload.get("gates", {}).items() if not passed]
        raise RuntimeError(f"data-quality audit failed ({audit_path}): {failed}")
    return payload, file_fingerprint(audit_path)


def apply_experiment_view(
    dataframe: pd.DataFrame,
    *,
    include_field_names: Optional[Tuple[str, ...]],
    include_label_names: Optional[Tuple[str, ...]],
) -> pd.DataFrame:
    view = dataframe
    if include_label_names is not None:
        allowed_labels = {str(label) for label in include_label_names}
        view = view[view["label"].astype(str).isin(allowed_labels)]
    if include_field_names is not None:
        metadata = ("frame_num", "frame.number", "label", "stream_id")
        allowed_columns = set(include_field_names) | set(metadata)
        columns = [column for column in view.columns if column in allowed_columns]
        view = view.loc[:, columns]
    return view.reset_index(drop=True)


def train_supervised_flow_stage_b(
    model: HierarchicalMoE,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: torch.device,
    num_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    exp_tag: str,
    head_gate_warmup_epochs: int = 0,
    gate_lr_multiplier: float = 1.0,
    expert_lr_multiplier: float = 1.0,
    shared_embedding_lr_multiplier: float = 1.0,
    l2_sp_weight: float = 0.0,
    shared_l2_sp_weight: float = 0.0,
    l2_sp_groups: Sequence[str] = STAGE_B_EXPERT_GROUPS,
    route_anchor_weight: float = 0.0,
    route_anchor_tolerance: float = 0.05,
    record_group_drift_every_n_epochs: int = 5,
    stage_a_reference_parameters: Optional[Mapping[str, torch.Tensor]] = None,
    eval_every_n_epochs: int = 1,
    teacher_model: Optional[HierarchicalMoE] = None,
    projector: Optional[ExpertProjectorMLP] = None,
    lambda_emb: float = 0.0,
    best_ckpt_path: Optional[Path] = None,
    last_ckpt_path: Optional[Path] = None,
    teacher_collate_fn: Optional[Any] = None,
    drop_field_names: Optional[List[str]] = None,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
    enable_diagnostics: bool = False,
    gradient_diagnostics_every_n_epochs: int = 5,
    gradient_diagnostics_batches: int = 1,
    tcp_anchor_weight: float = 0.0,
    enable_tcp_anchor_telemetry: bool = False,
    tcp_anchor_packets_per_flow: int = 32,
    tcp_anchor_position_bin_edges: Sequence[float] = (0.0, 0.125, 0.25, 0.5, 1.0),
    tcp_anchor_record_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_handshake_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_total_budgets: Sequence[float] | float = 1.0,
    tcp_anchor_total_weight: float = 1.0,
    tcp_anchor_loss_mode: str = "ratio",
    tcp_anchor_telemetry_mode: str = "full",
    tcp_anchor_start_epoch: int = 1,
    tcp_anchor_warmup_epochs: int = 1,
    optimizer_impl: str = "adamw",
    profile_warmup_steps: int = 0,
    profile_measured_steps: int = 0,
    kd_alpha: float = 0.0,
    kd_temperature: float = 2.0,
    no_decay_gates: bool = False,
    field_gate_entropy_weight: float = 0.0,
    router_z_weight: float = 0.0,
    router_floor_weight: float = 0.0,
    router_floor_tau: float = 0.25,
    flow_loss_mode: str = "ce",
    focal_gamma: float = 1.5,
    class_alpha: Optional[torch.Tensor] = None,
    informative_packet_aux_weight: float = 0.0,
) -> Dict[str, Any]:
    if not np.isfinite(float(kd_alpha)) or not (0.0 <= float(kd_alpha) <= 1.0):
        raise ValueError("kd_alpha must be finite and in [0.0, 1.0]")
    if not np.isfinite(float(kd_temperature)) or float(kd_temperature) <= 0.0:
        raise ValueError("kd_temperature must be finite and positive")
    normalized_l2_sp_groups = validate_stage_b_finetune_config(
        epochs=epochs,
        head_gate_warmup_epochs=head_gate_warmup_epochs,
        gate_lr_multiplier=gate_lr_multiplier,
        expert_lr_multiplier=expert_lr_multiplier,
        shared_embedding_lr_multiplier=shared_embedding_lr_multiplier,
        l2_sp_weight=l2_sp_weight,
        shared_l2_sp_weight=shared_l2_sp_weight,
        l2_sp_groups=l2_sp_groups,
        route_anchor_weight=route_anchor_weight,
        route_anchor_tolerance=route_anchor_tolerance,
        record_group_drift_every_n_epochs=record_group_drift_every_n_epochs,
    )
    if not np.isfinite(float(tcp_anchor_weight)) or float(tcp_anchor_weight) < 0.0:
        raise ValueError("tcp_anchor_weight must be finite and non-negative")
    if int(gradient_diagnostics_every_n_epochs) < 1:
        raise ValueError("gradient_diagnostics_every_n_epochs must be at least 1")
    if int(gradient_diagnostics_batches) < 0:
        raise ValueError("gradient_diagnostics_batches must be non-negative")
    tcp_anchor_effective_weight(
        tcp_anchor_weight,
        1,
        start_epoch=tcp_anchor_start_epoch,
        warmup_epochs=tcp_anchor_warmup_epochs,
    )
    tcp_anchor_loss_mode = str(tcp_anchor_loss_mode).strip().lower()
    if tcp_anchor_loss_mode not in {"ratio", "bounded_share"}:
        raise ValueError("tcp_anchor_loss_mode must be ratio or bounded_share")
    tcp_anchor_telemetry_mode = str(tcp_anchor_telemetry_mode).strip().lower()
    if tcp_anchor_telemetry_mode not in {"summary", "full"}:
        raise ValueError("tcp_anchor_telemetry_mode must be summary or full")
    tcp_anchor_enabled = bool(enable_tcp_anchor_telemetry) or float(tcp_anchor_weight) > 0.0
    route_anchor_enabled = float(route_anchor_weight) > 0.0
    if stage_a_reference_parameters is None:
        stage_a_reference_parameters = clone_named_parameters(model)
    reference_names = set(stage_a_reference_parameters)
    model_names = {str(name) for name, _ in model.named_parameters()}
    if reference_names != model_names:
        missing = sorted(model_names.difference(reference_names))
        extra = sorted(reference_names.difference(model_names))
        raise ValueError(
            "Stage A reference parameter names do not match Stage B model; "
            f"missing={missing}, extra={extra}"
        )
    drift_reference = {
        str(name): tensor.detach().cpu().clone()
        for name, tensor in stage_a_reference_parameters.items()
    }
    stage_a_reference_sha256 = state_dict_sha256(drift_reference)
    fine_tuning_policy = {
        "head_gate_warmup_epochs": int(head_gate_warmup_epochs),
        "gate_lr_multiplier": float(gate_lr_multiplier),
        "expert_lr_multiplier": float(expert_lr_multiplier),
        "shared_embedding_lr_multiplier": float(shared_embedding_lr_multiplier),
        "l2_sp_weight": float(l2_sp_weight),
        "shared_l2_sp_weight": float(shared_l2_sp_weight),
        "l2_sp_groups": list(normalized_l2_sp_groups),
        "route_anchor_weight": float(route_anchor_weight),
        "route_anchor_tolerance": float(route_anchor_tolerance),
        "record_group_drift_every_n_epochs": int(
            record_group_drift_every_n_epochs
        ),
        "effective_flow_logit_aggregation": "mean_logits",
        "optimizer_impl": str(optimizer_impl),
    }
    effective_checkpoint_metadata = {
        **(checkpoint_metadata or {}),
        "stage_b_fine_tuning_policy": fine_tuning_policy,
        "stage_a_reference_state_dict_sha256": stage_a_reference_sha256,
    }
    l2_sp_reference: Dict[str, torch.Tensor] = {}
    if float(l2_sp_weight) > 0.0 or float(shared_l2_sp_weight) > 0.0:
        selected_groups = set(normalized_l2_sp_groups)
        if float(shared_l2_sp_weight) > 0.0:
            selected_groups.add("shared_embedding")
        for parameter_name, parameter in model.named_parameters():
            if parameter_group_name(str(parameter_name)) in selected_groups:
                baseline = stage_a_reference_parameters[str(parameter_name)]
                if baseline.shape != parameter.shape:
                    raise ValueError(
                        f"Stage A reference shape mismatch for {parameter_name!r}"
                    )
                l2_sp_reference[str(parameter_name)] = baseline.detach().to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                ).clone()
    reference_gating_network: Optional[nn.Module] = None
    if route_anchor_enabled:
        if not hasattr(model, "gating_network"):
            raise ValueError("route anchor requires model.gating_network")
        reference_gating_network = copy.deepcopy(model.gating_network).to(device)
        reference_gating_network.eval()
        set_requires_grad(reference_gating_network, False)
    optimizer, optimizer_group_metadata, optimizer_group_parameters = (
        build_stage_b_optimizer(
            model,
            lr=lr,
            weight_decay=weight_decay,
            gate_lr_multiplier=gate_lr_multiplier,
            expert_lr_multiplier=expert_lr_multiplier,
            shared_embedding_lr_multiplier=shared_embedding_lr_multiplier,
            projector=projector,
            optimizer_impl=optimizer_impl,
            device=device,
            no_decay_gates=bool(no_decay_gates),
        )
    )
    flow_loss_mode_norm = str(flow_loss_mode).strip().lower()
    if flow_loss_mode_norm == "class_balanced_focal":
        supervised_criterion: Optional[nn.Module] = ClassBalancedFocalLoss(
            alpha=class_alpha,
            gamma=float(focal_gamma),
        ).to(device)
    elif flow_loss_mode_norm == "ce":
        supervised_criterion = None
    else:
        raise ValueError(f"Unsupported flow_loss_mode: {flow_loss_mode!r}")
    params = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    best_val_f1 = -1.0
    best_epoch: Optional[int] = None
    best_state = None
    best_projector_state = None
    best_parameter_drift: Optional[Dict[str, Dict[str, float]]] = None
    history: List[Dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    stage_started_at = time.perf_counter()
    completed_steps = 0
    completed_packets = 0
    completed_flows = 0
    cuda_timer = StageACudaTimer(device, profile_warmup_steps, profile_measured_steps, marks=STAGE_B_TIMING_MARKS)
    need_embedding_distill = teacher_model is not None and float(lambda_emb) > 0.0
    need_logits_kd = teacher_model is not None and float(kd_alpha) > 0.0

    for epoch in range(int(max(0, epochs))):
        stage_b_phase, active_stage_b_groups, trainable_parameter_count = (
            apply_stage_b_trainability(
                model,
                epoch=epoch + 1,
                head_gate_warmup_epochs=head_gate_warmup_epochs,
            )
        )
        if projector is not None:
            set_requires_grad(projector, True)
        effective_tcp_anchor_weight = tcp_anchor_effective_weight(
            tcp_anchor_weight,
            epoch + 1,
            start_epoch=tcp_anchor_start_epoch,
            warmup_epochs=tcp_anchor_warmup_epochs,
        )
        set_loader_epoch(train_loader, epoch)
        model.train()
        epoch_metrics = DeviceWeightedMetrics(
            names=(
                "loss", "emb", "l2_sp", "weighted_l2_sp", "shared_l2_sp",
                "weighted_shared_l2_sp", "route_anchor", "weighted_route_anchor",
                "tcp_anchor", "weighted_tcp_anchor",
                *(f"l2_sp_group::{group}" for group in normalized_l2_sp_groups),
            ),
            weights=(
                1.0, 1.0, 1.0, float(l2_sp_weight), 1.0,
                float(shared_l2_sp_weight), 1.0, float(route_anchor_weight),
                1.0, effective_tcp_anchor_weight,
                *(1.0 for _ in normalized_l2_sp_groups),
            ),
            device=device,
        )
        running_route_anchor_stats: Dict[str, float] = {}
        route_anchor_stat_steps = 0
        total_items = 0
        running_tcp_anchor_stats: Dict[str, float] = {}
        running_tcp_anchor_samples: Dict[str, Dict[str, List[float]]] = {}
        tcp_anchor_stat_steps = 0
        running_gradient_norms: Dict[str, float] = {}
        gradient_steps = 0
        running_objective_gradient_metrics: Dict[str, float] = {}
        objective_gradient_diagnostic_steps = 0

        loader_wait_started_at = time.perf_counter()
        for batch_index, batch in enumerate(tqdm(
            train_loader,
            desc=f"[{exp_tag}] Train epoch {epoch+1}/{epochs}",
            leave=True,
        )):
            # Free the previous step's gradient storage before the new forward
            # and avoid overlapping it with the next batch's activations.
            cuda_timer.begin(completed_steps, time.perf_counter() - loader_wait_started_at)
            optimizer.zero_grad(set_to_none=True)
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
            any_key = get_primary_expert_key(batch)
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            if flow_ids is None:
                raise RuntimeError("flow_ids missing in batch")

            cuda_timer.mark("h2d")
            student_exp = None
            teacher_exp = None
            teacher_in = None
            need_moe_details = tcp_anchor_enabled or route_anchor_enabled
            if need_embedding_distill and need_moe_details:
                try:
                    logits, step_gates, student_exp, moe_details = model(
                        batch,
                        return_expert_embeddings=True,
                        return_moe_details=True,
                    )
                except TypeError as exc:
                    raise RuntimeError(
                        "Stage B routing regularization requires a model that supports "
                        "return_moe_details (SparseHierarchicalMoE)"
                    ) from exc
            elif need_embedding_distill:
                logits, step_gates, student_exp = model(batch, return_expert_embeddings=True)
                moe_details = None
            elif need_moe_details:
                try:
                    logits, step_gates, moe_details = model(batch, return_moe_details=True)
                except TypeError as exc:
                    raise RuntimeError(
                        "Stage B routing regularization requires a model that supports "
                        "return_moe_details (SparseHierarchicalMoE)"
                    ) from exc
            else:
                logits, step_gates = model(batch, return_expert_embeddings=False)
                moe_details = None
            cuda_timer.mark("forward")
            flow_logits, flow_labels, _ = aggregate_logits_by_flow_tensor(
                packet_logits=logits,
                packet_labels=labels,
                flow_ids=flow_ids,
                num_classes=num_classes,
                method="mean_logits",
            )
            if flow_logits.size(0) == 0:
                loader_wait_started_at = time.perf_counter()
                continue

            loss_ce = (
                supervised_criterion(flow_logits, flow_labels)
                if supervised_criterion is not None
                else F.cross_entropy(flow_logits, flow_labels)
            )
            teacher_logits = None
            if need_logits_kd or need_embedding_distill:
                if teacher_collate_fn is not None and "__indices__" in batch:
                    idx_tensor = batch["__indices__"]
                    idx_list = [int(x) for x in idx_tensor.detach().cpu().tolist()]
                    teacher_in = teacher_collate_fn(idx_list)
                    teacher_in = move_batch_to_device(teacher_in, device)
                else:
                    teacher_in = batch
                teacher_in = maybe_drop_fields_from_batch(teacher_in, drop_field_names=drop_field_names)
                with torch.no_grad():
                    if need_embedding_distill:
                        teacher_logits, _, teacher_exp = teacher_model(
                            teacher_in, return_expert_embeddings=True
                        )
                    else:
                        teacher_logits, _ = teacher_model(
                            teacher_in, return_expert_embeddings=False
                        )
            if need_logits_kd and teacher_logits is not None:
                teacher_flow_logits, _, _ = aggregate_logits_by_flow_tensor(
                    packet_logits=teacher_logits,
                    packet_labels=labels,
                    flow_ids=flow_ids,
                    num_classes=num_classes,
                    method="mean_logits",
                )
                kd_t = max(float(kd_temperature), 1e-6)
                loss_kd = (
                    F.kl_div(
                        F.log_softmax(flow_logits / kd_t, dim=1),
                        F.softmax(teacher_flow_logits.detach() / kd_t, dim=1),
                        reduction="batchmean",
                    )
                    * (kd_t * kd_t)
                )
                loss_supervised = (1.0 - float(kd_alpha)) * loss_ce + float(kd_alpha) * loss_kd
            else:
                loss_supervised = loss_ce
            loss = loss_supervised
            loss_l2_sp = torch.zeros_like(loss_supervised)
            l2_sp_group_values: Dict[str, torch.Tensor] = {}
            if float(l2_sp_weight) > 0.0:
                loss_l2_sp, l2_sp_group_values = stage_b_l2_sp_tensor_loss(
                    model,
                    l2_sp_reference,
                    normalized_l2_sp_groups,
                )
                loss = loss + float(l2_sp_weight) * loss_l2_sp
            loss_shared_l2_sp = torch.zeros_like(loss_supervised)
            shared_l2_sp_group_values: Dict[str, torch.Tensor] = {}
            if float(shared_l2_sp_weight) > 0.0:
                loss_shared_l2_sp, shared_l2_sp_group_values = stage_b_l2_sp_tensor_loss(
                    model,
                    l2_sp_reference,
                    ("shared_embedding",),
                )
                loss = loss + float(shared_l2_sp_weight) * loss_shared_l2_sp
            loss_route_anchor = torch.zeros_like(loss_supervised)
            route_anchor_stats: Dict[str, float] = {}
            if route_anchor_enabled:
                if reference_gating_network is None or moe_details is None:
                    raise RuntimeError("route-anchor runtime was not initialized")
                loss_route_anchor, route_anchor_stats = stage_b_route_anchor_loss(
                    model,
                    reference_gating_network,
                    moe_details,
                    tolerance=route_anchor_tolerance,
                )
                loss = loss + float(route_anchor_weight) * loss_route_anchor
            loss_tcp_anchor = torch.zeros_like(loss_supervised)
            anchor_stats: Dict[str, Any] = {}
            if tcp_anchor_enabled:
                loss_tcp_anchor, anchor_stats = tcp_anchor_influence_loss(
                    model,
                    moe_details,
                    batch,
                    packets_per_flow=tcp_anchor_packets_per_flow,
                    position_bin_edges=tcp_anchor_position_bin_edges,
                    record_budgets=tcp_anchor_record_budgets,
                    handshake_budgets=tcp_anchor_handshake_budgets,
                    total_budgets=tcp_anchor_total_budgets,
                    total_weight=tcp_anchor_total_weight,
                    loss_mode=tcp_anchor_loss_mode,
                    collect_detailed_telemetry=(
                        bool(enable_tcp_anchor_telemetry)
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                    return_ratio_samples=(
                        bool(enable_tcp_anchor_telemetry)
                        and tcp_anchor_telemetry_mode == "full"
                    ),
                )
                if enable_tcp_anchor_telemetry:
                    _accumulate_tcp_anchor_samples(
                        running_tcp_anchor_samples,
                        anchor_stats.pop("ratio_samples", {}),
                    )
                loss = loss + effective_tcp_anchor_weight * loss_tcp_anchor
            loss_emb = torch.zeros((), device=loss.device, dtype=loss.dtype)
            if need_embedding_distill and teacher_exp is not None:
                loss_emb = embedding_distill_loss_mse(student_exp, teacher_exp, projector=projector)
                loss = loss + float(lambda_emb) * loss_emb
            if float(informative_packet_aux_weight) > 0.0 and hasattr(model, "compute_informative_packet_aux_loss"):
                loss_pkt_aux = model.compute_informative_packet_aux_loss(
                    labels,
                    batch.get("informative_mask"),
                    loss_fn=supervised_criterion,
                )
                loss = loss + float(informative_packet_aux_weight) * loss_pkt_aux
            if (float(router_z_weight) > 0.0 or float(router_floor_weight) > 0.0) and hasattr(
                model, "compute_router_anticollapse_loss"
            ):
                loss_router_reg = model.compute_router_anticollapse_loss(
                    z_weight=float(router_z_weight),
                    floor_weight=float(router_floor_weight),
                    floor_tau=float(router_floor_tau),
                )
                loss = loss + loss_router_reg
            if float(field_gate_entropy_weight) > 0.0 and hasattr(model, "compute_field_gate_entropy"):
                loss_gate_ent = model.compute_field_gate_entropy(step_gates)
                loss = loss + float(field_gate_entropy_weight) * loss_gate_ent
            cuda_timer.mark("loss")
            should_diagnose_objectives = (
                enable_diagnostics
                and (
                    effective_tcp_anchor_weight > 0.0
                    or (
                        float(l2_sp_weight) > 0.0
                        and (epoch + 1) > int(head_gate_warmup_epochs)
                    )
                    or (
                        float(shared_l2_sp_weight) > 0.0
                        and (epoch + 1) > int(head_gate_warmup_epochs)
                    )
                    or route_anchor_enabled
                )
                and int(gradient_diagnostics_batches) > 0
                and (epoch + 1) % int(gradient_diagnostics_every_n_epochs) == 0
                and batch_index < int(gradient_diagnostics_batches)
            )
            if should_diagnose_objectives:
                diagnostic_objectives = {"instance": loss_supervised}
                if effective_tcp_anchor_weight > 0.0:
                    diagnostic_objectives["tcp_anchor"] = (
                        effective_tcp_anchor_weight * loss_tcp_anchor
                    )
                if float(l2_sp_weight) > 0.0:
                    diagnostic_objectives["l2_sp"] = float(l2_sp_weight) * loss_l2_sp
                if float(shared_l2_sp_weight) > 0.0:
                    diagnostic_objectives["shared_l2_sp"] = (
                        float(shared_l2_sp_weight) * loss_shared_l2_sp
                    )
                if route_anchor_enabled:
                    diagnostic_objectives["route_anchor"] = (
                        float(route_anchor_weight) * loss_route_anchor
                    )
                for metric_name, metric_value in objective_gradient_interactions(
                    model,
                    diagnostic_objectives,
                ).items():
                    running_objective_gradient_metrics[metric_name] = (
                        running_objective_gradient_metrics.get(metric_name, 0.0)
                        + float(metric_value)
                    )
                objective_gradient_diagnostic_steps += 1

            loss.backward()
            cuda_timer.mark("backward")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if enable_diagnostics:
                for group, value in gradient_norms_by_group(model).items():
                    running_gradient_norms[group] = running_gradient_norms.get(group, 0.0) + value
                gradient_steps += 1
            optimizer.step()
            for group_name, group_parameters in optimizer_group_parameters.items():
                if optimizer_group_metadata[group_name]["first_optimizer_state_epoch"] is not None:
                    continue
                if any(parameter in optimizer.state for parameter in group_parameters):
                    optimizer_group_metadata[group_name]["first_optimizer_state_epoch"] = int(
                        epoch + 1
                    )

            cuda_timer.mark("optimizer")
            epoch_metrics.update(
                (
                    loss, loss_emb, loss_l2_sp, loss_l2_sp, loss_shared_l2_sp,
                    loss_shared_l2_sp, loss_route_anchor, loss_route_anchor,
                    loss_tcp_anchor, loss_tcp_anchor,
                    *(l2_sp_group_values.get(group, loss_l2_sp)
                      for group in normalized_l2_sp_groups),
                ),
                int(flow_labels.size(0)),
            )
            if route_anchor_enabled:
                for metric_name, metric_value in route_anchor_stats.items():
                    running_route_anchor_stats[metric_name] = (
                        running_route_anchor_stats.get(metric_name, 0.0)
                        + float(metric_value)
                    )
                route_anchor_stat_steps += 1
            if tcp_anchor_enabled:
                for metric_name, metric_value in anchor_stats.items():
                    running_tcp_anchor_stats[metric_name] = (
                        running_tcp_anchor_stats.get(metric_name, 0.0)
                        + float(metric_value)
                    )
                tcp_anchor_stat_steps += 1
            total_items += int(flow_labels.size(0))
            completed_steps += 1
            completed_packets += int(flow_ids.numel())
            completed_flows += int(flow_labels.size(0))
            cuda_timer.mark("metrics")
            cuda_timer.finish(packets=int(flow_ids.numel()), flows=int(flow_labels.size(0)))
            del (
                batch,
                labels,
                flow_ids,
                logits,
                flow_logits,
                flow_labels,
                student_exp,
                teacher_exp,
                teacher_in,
                moe_details,
                loss_tcp_anchor,
                loss_supervised,
                loss_l2_sp,
                loss_shared_l2_sp,
                loss_route_anchor,
                loss_emb,
                loss,
            )
            loader_wait_started_at = time.perf_counter()

        metric_sums = epoch_metrics.sums()
        rec: Dict[str, Any] = {
            "epoch": float(epoch + 1),
            "train_loss": metric_sums["loss"] / max(1, total_items),
            "emb_loss": metric_sums["emb"] / max(1, total_items),
            "l2_sp_loss": metric_sums["l2_sp"] / max(1, total_items),
            "weighted_l2_sp_loss": metric_sums["weighted_l2_sp"] / max(1, total_items),
            "shared_l2_sp_loss": metric_sums["shared_l2_sp"] / max(1, total_items),
            "weighted_shared_l2_sp_loss": (
                metric_sums["weighted_shared_l2_sp"] / max(1, total_items)
            ),
            "route_anchor_loss": metric_sums["route_anchor"] / max(1, total_items),
            "weighted_route_anchor_loss": (
                metric_sums["weighted_route_anchor"] / max(1, total_items)
            ),
            "tcp_anchor_loss": metric_sums["tcp_anchor"] / max(1, total_items),
            "weighted_tcp_anchor_loss": metric_sums["weighted_tcp_anchor"] / max(1, total_items),
            "tcp_anchor_effective_weight": effective_tcp_anchor_weight,
            "stage_b_phase": stage_b_phase,
            "stage_b_unfrozen_groups": list(active_stage_b_groups),
            "stage_b_trainable_parameter_count": int(trainable_parameter_count),
        }
        for group_name in normalized_l2_sp_groups:
            rec[f"l2_sp_loss_{group_name}"] = metric_sums[f"l2_sp_group::{group_name}"] / max(1, total_items)
        if float(shared_l2_sp_weight) > 0.0:
            rec["l2_sp_loss_shared_embedding"] = float(
                metric_sums["shared_l2_sp"] / max(1, total_items)
            )
        for metric_name, total_value in running_route_anchor_stats.items():
            rec[f"route_anchor_{metric_name}"] = float(total_value) / max(
                1, route_anchor_stat_steps
            )
        for optimizer_group in optimizer.param_groups:
            group_name = str(optimizer_group.get("stage_b_group_name", "unknown"))
            rec[f"stage_b_lr_{group_name}"] = float(optimizer_group["lr"])
        for metric_name, total_value in running_tcp_anchor_stats.items():
            rec[f"tcp_anchor_{metric_name}"] = float(total_value) / max(
                1, tcp_anchor_stat_steps
            )
        _write_tcp_anchor_epoch_quantiles(rec, running_tcp_anchor_samples)
        if enable_diagnostics:
            for group, total_norm in running_gradient_norms.items():
                rec[f"gradient_norm_{group}"] = float(total_norm) / max(1, gradient_steps)
            rec["objective_gradient_diagnostic_steps"] = float(
                objective_gradient_diagnostic_steps
            )
            for metric_name, total_value in running_objective_gradient_metrics.items():
                rec[metric_name] = float(total_value) / max(
                    1, objective_gradient_diagnostic_steps
                )
        if (
            int(record_group_drift_every_n_epochs) > 0
            and (
                (epoch + 1) % int(record_group_drift_every_n_epochs) == 0
                or epoch + 1 == int(epochs)
            )
        ):
            epoch_drift = relative_parameter_drift(model, drift_reference)
            for group_name, group_values in epoch_drift.items():
                rec[f"stage_b_relative_drift_{group_name}"] = float(
                    group_values["relative_l2"]
                )

        should_eval = (
            val_loader is not None
            and (
                ((epoch + 1) % max(1, int(eval_every_n_epochs)) == 0)
                or (epoch + 1 == int(max(1, epochs)))
            )
        )
        if should_eval:
            val_metrics = evaluate_flow(
                model, val_loader, device, num_classes, exp_tag=exp_tag, drop_field_names=drop_field_names
            )
            rec["val_f1_macro"] = float(val_metrics["f1_macro"])
            rec["val_acc"] = float(val_metrics["accuracy"])
            if rec["val_f1_macro"] > best_val_f1:
                best_val_f1 = rec["val_f1_macro"]
                best_epoch = int(epoch + 1)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_parameter_drift = relative_parameter_drift(model, drift_reference)
                if projector is not None:
                    best_projector_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
                if best_ckpt_path is not None:
                    payload = build_checkpoint_payload(
                        model=model,
                        projector=projector,
                        checkpoint_metadata=effective_checkpoint_metadata,
                        epoch=best_epoch,
                        best_val_f1_macro=best_val_f1,
                        checkpoint_kind="best",
                    )
                    torch.save(payload, best_ckpt_path)

        history.append(rec)
        if should_eval and device.type == "cuda":
            torch.cuda.empty_cache()

    if last_ckpt_path is not None:
        payload = build_checkpoint_payload(
            model=model,
            projector=projector,
            checkpoint_metadata=effective_checkpoint_metadata,
            epoch=int(max(0, epochs)),
            best_val_f1_macro=float(best_val_f1) if best_val_f1 >= 0 else None,
            checkpoint_kind="last",
        )
        torch.save(payload, last_ckpt_path)

    last_parameter_drift = relative_parameter_drift(model, drift_reference)
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if projector is not None and best_projector_state is not None:
            projector.load_state_dict(best_projector_state, strict=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = float(time.perf_counter() - stage_started_at)
    cuda_peak_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    cuda_peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    return {
        "cuda_timing": cuda_timer.finalize(),
        "completed_packets": completed_packets,
        "completed_flows": completed_flows,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_val_f1) if best_val_f1 >= 0 else None,
        "optimizer": {
            "name": "AdamW",
            "state_source": "fresh",
            "recreated_after_stage_a": True,
            "trainable_parameter_count": int(
                sum(parameter.numel() for parameter in params if parameter.requires_grad)
            ),
            "model_trainable_parameter_groups": trainable_parameter_counts_by_group(model),
            "parameter_groups": optimizer_group_metadata,
        },
        "fine_tuning_policy": fine_tuning_policy,
        "stage_a_reference_state_dict_sha256": stage_a_reference_sha256,
        "best_parameter_drift_from_stage_a": best_parameter_drift,
        "last_parameter_drift_from_stage_a": last_parameter_drift,
        "cuda_peak_allocated_bytes": cuda_peak_allocated,
        "cuda_peak_reserved_bytes": cuda_peak_reserved,
        "elapsed_seconds": elapsed_seconds,
        "completed_steps": int(completed_steps),
        "steps_per_second": float(completed_steps / elapsed_seconds) if elapsed_seconds > 0 else None,
        "mean_epoch_seconds": float(elapsed_seconds / max(1, int(epochs))),
        "optimizer_impl": str(optimizer_impl),
        "tcp_anchor_regularization": {
            "enabled": float(tcp_anchor_weight) > 0.0,
            "telemetry": bool(enable_tcp_anchor_telemetry),
            "weight": float(tcp_anchor_weight),
            "loss_mode": str(tcp_anchor_loss_mode),
            "telemetry_mode": str(tcp_anchor_telemetry_mode),
            "start_epoch": int(tcp_anchor_start_epoch),
            "warmup_epochs": int(tcp_anchor_warmup_epochs),
            "packets_per_flow": int(tcp_anchor_packets_per_flow),
            "position_bin_edges": [float(value) for value in tcp_anchor_position_bin_edges],
        },
        "route_anchor_regularization": {
            "enabled": route_anchor_enabled,
            "weight": float(route_anchor_weight),
            "tolerance": float(route_anchor_tolerance),
            "reference_parameter_count": int(
                sum(parameter.numel() for parameter in reference_gating_network.parameters())
            ) if reference_gating_network is not None else 0,
        },
    }


@dataclass
class RunConfig:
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
    batch_size: int = 1024
    num_workers: int = 2
    persistent_workers: bool = True
    prefetch_factor: int = 2
    teacher_hidden_dim: int = 128
    student_hidden_dim: int = 32
    student_init_mode: str = "random"
    init_student_metadata_path: Optional[str] = None
    stage_a_checkpoint_override: Optional[str] = None
    num_heads: int = 4
    dropout_rate: float = 0.1
    stage_a_epochs: int = 100
    stage_b_epochs: int = 100
    eval_every_n_epochs: int = 5
    stage_a_selection_policy: str = "fixed_last"
    ssl_objective_version: str = "ssl_fixed_last_flow_presence_v3"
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
    stage_b_kd_alpha: float = 0.0
    stage_b_kd_temperature: float = 2.0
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
    enable_embedding_distill: bool = True
    lambda_emb_stage_a: float = 0.3
    lambda_emb_stage_a3: Optional[float] = 0.3
    lambda_emb_stage_b: float = 0.05
    enable_three_phase_warmup: bool = True
    warmup_epochs_self: int = 10
    warmup_epochs_proj: int = 1
    joint_distill_epochs: int = 80
    self_use_layer_loss: bool = False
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
    enabled_layers: Tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    enable_virtual_sink: bool = True
    virtual_sink_name: str = "__VIRTUAL_SINK__"
    drop_field_names: Tuple[str, ...] = DEFAULT_DROP_FIELD_NAMES
    data_quality_audit_path: Optional[str] = None
    require_data_quality_audit: bool = False
    require_clean_worktree: bool = False
    seed: int = 42


USER_SETTINGS: Dict[str, Any] = {
    # ==============================
    # Edit Here Before Running
    # ==============================
    "dataset_name": "cstnet_tls_1.3",
    "root_path": "./data/processed",
    "config_path": "./Data/fields_embedding_configs_v1.yaml",
    "vocab_path_override": None,
    "include_field_names": None,
    "include_label_names": None,
    "dataset_backend": "csv",
    "model_ready_cache_path": None,
    "model_ready_cache_root": None,
    "model_ready_cache_policy": "require",
    "packet_selection_policy": "first_n",
    "model_ready_num_workers": None,
    "model_ready_static_batch_cache_size": 4,
    "model_ready_share_memory": True,
    # If None, script will use the default naming rule:
    # ./outputs/distilled_ptg/{dataset_name}/{dataset_name}_ptgd_topk5_plusk_noroot_sink.json
    "distilled_spec_path": None,
    # You can change experiment names or disable one branch.
    "run_full": True,
    "run_distilled": True,
    "full_experiment_name": "full",
    "distilled_experiment_name": "distilled",
    # Training/runtime parameters
    "batch_size": 1024,
    "num_workers": 2,
    "persistent_workers": True,
    "prefetch_factor": 2,
    "stage_a_epochs": 100,
    "stage_b_epochs": 100,
    "eval_every_n_epochs": 5,
    "stage_a_selection_policy": "fixed_last",
    "ssl_objective_version": "ssl_fixed_last_flow_presence_v3",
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
    "teacher_hidden_dim": 128,
    "student_hidden_dim": 32,
    "student_init_mode": "random",
    "init_student_metadata_path": None,
    "stage_a_checkpoint_override": None,
    "num_heads": 4,
    "dropout_rate": 0.1,
    "enable_embedding_distill": True,
    "lambda_emb_stage_a": 0.3,
    "lambda_emb_stage_a3": 0.3,
    "lambda_emb_stage_b": 0.05,
    "enable_three_phase_warmup": True,
    "warmup_epochs_self": 10,
    "warmup_epochs_proj": 1,
    "joint_distill_epochs": 80,
    "self_use_layer_loss": False,
    "drop_field_names": list(DEFAULT_DROP_FIELD_NAMES),
    "data_quality_audit_path": None,
    "require_data_quality_audit": False,
    "require_clean_worktree": False,
    "seed": 42,
    # Output root; final run dir = {output_root}/{dataset_name}/distill_comparison/{timestamp}
    "output_root": "./outputs",
}


def make_run_config_from_user_settings(settings: Dict[str, Any]) -> RunConfig:
    cfg = RunConfig()
    for k, v in settings.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    for name in (
        "tcp_anchor_position_bin_edges",
        "tcp_anchor_record_budgets",
        "tcp_anchor_handshake_budgets",
        "tcp_anchor_total_budgets",
        "stage_b_l2_sp_groups",
    ):
        value = getattr(cfg, name)
        if isinstance(value, list):
            if name == "stage_b_l2_sp_groups":
                setattr(cfg, name, tuple(str(item) for item in value))
            else:
                setattr(cfg, name, tuple(float(item) for item in value))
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
    return cfg


class CollateWithIndices:
    def __init__(self, dataset: GNNTrafficDataset):
        self.dataset = dataset

    def __call__(self, batch_indices: List[int]) -> Dict[str, Any]:
        out = self.dataset.collate_from_index(batch_indices)
        out["__indices__"] = torch.tensor(batch_indices, dtype=torch.long)
        return out


def run_single_experiment(
    name: str,
    distilled_graph_spec_path: Optional[str],
    cfg: RunConfig,
    out_dir: Path,
    device: torch.device,
    teacher_stage_a_ckpt: Optional[Path] = None,
    teacher_stage_b_ckpt: Optional[Path] = None,
    init_student_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    # Each experiment must be reproducible in isolation, regardless of cases run before it.
    set_seed(cfg.seed, deterministic=True)
    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    split_dir = Path(cfg.root_path) / "datasets_split" / cfg.dataset_name
    train_csv_path = split_dir / "train_set.csv"
    val_csv_path = split_dir / "validation_set.csv"
    test_csv_path = split_dir / "test_set.csv"
    vocab_path = (
        Path(cfg.vocab_path_override)
        if cfg.vocab_path_override
        else Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml"
    )
    reports_dir = Path(cfg.root_path) / "reports"
    audit_path = (
        Path(cfg.data_quality_audit_path)
        if cfg.data_quality_audit_path
        else reports_dir / f"{cfg.dataset_name}_data_quality_audit.json"
    )
    split_manifest_path = reports_dir / f"{cfg.dataset_name}_split_manifest.json"

    code_fingerprint = build_code_fingerprint(device)
    if cfg.require_clean_worktree and code_fingerprint.get("git_dirty"):
        raise RuntimeError("formal experiment requires a clean git worktree")
    data_quality_audit, data_quality_audit_fingerprint = load_data_quality_preflight(
        audit_path,
        required=cfg.require_data_quality_audit,
    )
    if cfg.enable_dynamic_flow_working_set:
        working_set = resolve_dynamic_flow_working_set(
            cfg.flow_micro_packets_per_flow,
            cfg.target_packets_per_device_batch,
            cfg.target_effective_flows_per_update,
            cfg.min_physical_flows_per_batch,
        )
        cfg.flow_macro_flows_per_batch = int(working_set["physical_flows_per_batch"])
    else:
        working_set = {
            "packets_per_flow": int(cfg.flow_micro_packets_per_flow),
            "target_packets_per_device_batch": int(
                cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch
            ),
            "target_effective_flows_per_update": int(cfg.flow_macro_flows_per_batch),
            "physical_flows_per_batch": int(cfg.flow_macro_flows_per_batch),
            "physical_packets_per_batch": int(
                cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch
            ),
            "gradient_accumulation_steps": 1,
        }

    requested_backend = str(cfg.dataset_backend).strip().lower()
    if requested_backend not in {"csv", "npz", "auto"}:
        raise ValueError(f"unsupported dataset_backend: {cfg.dataset_backend!r}")
    cache_policy = str(cfg.model_ready_cache_policy).strip().lower()
    if cache_policy not in {"require", "build_if_missing"}:
        raise ValueError(f"unsupported model_ready_cache_policy: {cfg.model_ready_cache_policy!r}")
    ready_dir = Path(cfg.model_ready_cache_path) if cfg.model_ready_cache_path else None
    dataset_backend = requested_backend
    if requested_backend in {"npz", "auto"} and ready_dir is None:
        if cfg.include_field_names is None or cfg.include_label_names is None:
            if requested_backend == "npz":
                raise ValueError("NPZ backend requires explicit include_field_names/include_label_names")
            dataset_backend = "csv"
        elif cfg.model_ready_cache_root:
            resolve_kwargs = {
                "cache_root": Path(cfg.model_ready_cache_root),
                "dataset_name": cfg.dataset_name,
                "packets_per_flow": cfg.flow_micro_packets_per_flow,
                "selection_policy": cfg.packet_selection_policy,
                "field_names": [
                    str(field)
                    for field in cfg.include_field_names
                    if str(field) not in set(cfg.drop_field_names)
                ],
                "label_names": cfg.include_label_names,
                "config_path": Path(cfg.config_path),
                "vocab_path": vocab_path,
                "use_port": cfg.use_port,
                "cache_policy": cache_policy,
                "split_paths": {
                    "train": train_csv_path,
                    "validation": val_csv_path,
                    "test": test_csv_path,
                },
                "counter_mode": cfg.counter_mode,
                "numerical_mode": cfg.numerical_mode,
            }
            try:
                ready_dir = resolve_ready_store(**resolve_kwargs)
                dataset_backend = "npz"
            except FileNotFoundError:
                if requested_backend == "npz":
                    raise
                dataset_backend = "csv"
        elif requested_backend == "npz":
            raise ValueError(
                "NPZ backend requires model_ready_cache_path or model_ready_cache_root"
            )
        else:
            dataset_backend = "csv"
    elif requested_backend == "auto":
        dataset_backend = "npz"
    ready_manifest = None
    train_df_raw = val_df_raw = test_df_raw = None
    train_df_effective = val_df_effective = test_df_effective = None
    train_df = val_df = test_df = None

    if dataset_backend == "csv":
        train_df_raw = pd.read_csv(train_csv_path, dtype=str)
        val_df_raw = pd.read_csv(val_csv_path, dtype=str) if val_csv_path.exists() else pd.DataFrame()
        test_df_raw = pd.read_csv(test_csv_path, dtype=str) if test_csv_path.exists() else pd.DataFrame()
        train_df_raw = apply_experiment_view(
            train_df_raw,
            include_field_names=cfg.include_field_names,
            include_label_names=cfg.include_label_names,
        )
        val_df_raw = apply_experiment_view(
            val_df_raw,
            include_field_names=cfg.include_field_names,
            include_label_names=cfg.include_label_names,
        )
        test_df_raw = apply_experiment_view(
            test_df_raw,
            include_field_names=cfg.include_field_names,
            include_label_names=cfg.include_label_names,
        )
        dataset_fingerprint = {
            "backend": "csv",
            "train": split_file_fingerprint(train_csv_path, train_df_raw),
            "validation": split_file_fingerprint(val_csv_path, val_df_raw),
            "test": split_file_fingerprint(test_csv_path, test_df_raw),
        }
        train_df_effective, train_dropped_columns = drop_configured_fields_from_dataframe(train_df_raw, cfg.drop_field_names)
        val_df_effective, val_dropped_columns = drop_configured_fields_from_dataframe(val_df_raw, cfg.drop_field_names)
        test_df_effective, test_dropped_columns = drop_configured_fields_from_dataframe(test_df_raw, cfg.drop_field_names)
        schema_drop_meta = {
            "requested_drop_field_names": [str(x) for x in cfg.drop_field_names],
            "dropped_columns_by_split": {
                "train": train_dropped_columns,
                "validation": val_dropped_columns,
                "test": test_dropped_columns,
            },
            "effective_columns_by_split": {
                "train": [str(x) for x in train_df_effective.columns],
                "validation": [str(x) for x in val_df_effective.columns],
                "test": [str(x) for x in test_df_effective.columns],
            },
        }
        label_to_id = build_label_mapping(train_df_effective, val_df_effective, test_df_effective)
        train_df = ensure_label_columns(train_df_effective, label_to_id)
        val_df = ensure_label_columns(val_df_effective, label_to_id) if len(val_df_effective) else pd.DataFrame()
        test_df = ensure_label_columns(test_df_effective, label_to_id) if len(test_df_effective) else pd.DataFrame()
        has_validation = len(val_df) > 0
        has_test = len(test_df) > 0
    else:
        if ready_dir is None:
            raise ValueError("model-ready cache could not be resolved")
        if cfg.include_field_names is None or cfg.include_label_names is None:
            raise ValueError("NPZ backend requires explicit include_field_names/include_label_names")
        ready_manifest = load_ready_manifest(
            ready_dir,
            expected_packets_per_flow=cfg.flow_micro_packets_per_flow,
        )
        if str(ready_manifest.get("packet_selection_policy")) != str(
            cfg.packet_selection_policy
        ):
            raise ValueError("model-ready cache packet selection policy mismatch")
        if str(ready_manifest.get("dataset_name")) != str(cfg.dataset_name):
            raise ValueError("model-ready cache dataset_name does not match run config")
        effective_field_names = [
            str(field)
            for field in cfg.include_field_names
            if str(field) not in set(cfg.drop_field_names)
        ]
        missing_ready_fields = sorted(
            set(effective_field_names) - set(ready_manifest["field_names"])
        )
        if missing_ready_fields:
            raise ValueError(f"model-ready cache is missing run fields: {missing_ready_fields}")
        requested_labels = sorted(str(label) for label in cfg.include_label_names)
        cached_labels = sorted(str(label) for label in ready_manifest["label_to_id"])
        if requested_labels != cached_labels:
            raise ValueError("model-ready cache label scope does not match run config")
        label_to_id = {
            str(label): int(index)
            for label, index in ready_manifest["label_to_id"].items()
        }
        ready_manifest_path = ready_dir / "manifest.json"
        canonical_manifest_path = Path(ready_manifest["canonical_dir"]) / "manifest.json"
        dataset_fingerprint = {
            "backend": "npz",
            "ready_fingerprint": ready_manifest["fingerprint"],
            "ready_manifest": file_fingerprint(ready_manifest_path),
            "canonical_fingerprint": ready_manifest["canonical_fingerprint"],
            "canonical_manifest": file_fingerprint(canonical_manifest_path),
            "packets_per_flow": int(ready_manifest["packets_per_flow"]),
            "packet_selection_policy": ready_manifest["packet_selection_policy"],
            "splits": ready_manifest["splits"],
        }
        dropped = [
            str(field) for field in cfg.drop_field_names if str(field) in cfg.include_field_names
        ]
        effective_columns = ["label", "label_id", "stream_id", *effective_field_names]
        schema_drop_meta = {
            "requested_drop_field_names": [str(x) for x in cfg.drop_field_names],
            "dropped_columns_by_split": {
                split: dropped for split in ("train", "validation", "test")
            },
            "effective_columns_by_split": {
                split: effective_columns for split in ("train", "validation", "test")
            },
        }
        has_validation = int(ready_manifest["splits"].get("validation", {}).get("effective_rows", 0)) > 0
        has_test = int(ready_manifest["splits"].get("test", {}).get("effective_rows", 0)) > 0
    experiment_metadata = {
        "experiment_name": str(name),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "distilled_graph_spec_path": distilled_graph_spec_path,
        "distilled_graph_spec_fingerprint": file_fingerprint(
            Path(distilled_graph_spec_path) if distilled_graph_spec_path else None
        ),
        "field_config_fingerprint": file_fingerprint(Path(cfg.config_path)),
        "vocabulary_fingerprint": file_fingerprint(vocab_path),
        "data_quality_audit_fingerprint": data_quality_audit_fingerprint,
        "split_manifest_fingerprint": file_fingerprint(split_manifest_path),
        "dataset_fingerprint": dataset_fingerprint,
        "schema_drop_meta": schema_drop_meta,
        "code_fingerprint": code_fingerprint,
    }

    effective_num_workers = (
        int(cfg.model_ready_num_workers)
        if dataset_backend == "npz" and cfg.model_ready_num_workers is not None
        else int(cfg.num_workers)
    )
    if effective_num_workers < 0:
        raise ValueError("effective num_workers must be non-negative")
    if cfg.compact_grouped_dispatch and dataset_backend != "npz":
        raise ValueError("compact grouped dispatch currently requires the NPZ backend")
    if (
        cfg.compact_grouped_dispatch
        and cfg.stage_a_concat_ssl_views
        and not cfg.stage_a_concat_compact_dispatch
    ):
        raise ValueError(
            "compact grouped dispatch with concatenated SSL views requires "
            "stage_a_concat_compact_dispatch=True"
        )
    csv_numerical_stats: Optional[Dict[str, Dict[str, float]]] = None

    def make_dataset(split_name: str, dataframe, graph_spec_path: Optional[str]):
        nonlocal csv_numerical_stats
        common = {
            "config_path": cfg.config_path,
            "vocab_path": str(vocab_path),
            "enabled_layers": list(cfg.enabled_layers),
            "use_flow_features": False,
            "use_ip_address": cfg.use_ip_address,
            "use_mac_address": cfg.use_mac_address,
            "use_port": cfg.use_port,
            "backbone_mode": "expert_local",
            "enable_virtual_sink": cfg.enable_virtual_sink,
            "virtual_sink_name": cfg.virtual_sink_name,
            "distilled_graph_spec_path": graph_spec_path,
            "counter_mode": cfg.counter_mode,
            "numerical_mode": cfg.numerical_mode,
            "ptg_root_mode": cfg.ptg_root_mode,
            "sink_in_readout": cfg.sink_in_readout,
            "enforce_physical_only_batch": cfg.enforce_physical_only_batch,
        }
        if dataset_backend == "npz":
            return MatrixTrafficDataset(
                ready_dir=ready_dir,
                split=split_name,
                view_field_names=[
                    str(field)
                    for field in cfg.include_field_names
                    if str(field) not in set(cfg.drop_field_names)
                ],
                expected_packets_per_flow=cfg.flow_micro_packets_per_flow,
                static_batch_cache_size=cfg.model_ready_static_batch_cache_size,
                share_memory=(cfg.model_ready_share_memory and effective_num_workers > 0),
                compact_grouped_dispatch=cfg.compact_grouped_dispatch,
                compact_always_keep_experts=("ip", "tcp_core"),
                **common,
            )
        ds = GNNTrafficDataset(
            dataframe,
            obfuscation_config=None,
            numerical_stats=(None if split_name == "train" else csv_numerical_stats),
            fit_packets_per_flow=cfg.flow_micro_packets_per_flow,
            **common,
        )
        if split_name == "train" and cfg.numerical_mode == "presence_norm_v2":
            csv_numerical_stats = dict(ds.numerical_stats)
        return ds

    train_dataset = make_dataset("train", train_df, distilled_graph_spec_path)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(cfg.seed)
    train_collate = CollateWithIndices(train_dataset)
    common_loader_kwargs = {
        "num_workers": effective_num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "collate_fn": train_collate,
        "persistent_workers": (cfg.persistent_workers and effective_num_workers > 0),
        "generator": loader_generator,
    }
    if effective_num_workers > 0:
        common_loader_kwargs["prefetch_factor"] = cfg.prefetch_factor

    if cfg.enable_flow_centric_batching:
        train_batch_sampler = FlowCentricBatchSampler(
            flow_ids=train_dataset.flow_ids,
            packets_per_flow=cfg.flow_micro_packets_per_flow,
            flows_per_batch=cfg.flow_macro_flows_per_batch,
            shuffle_flows=True,
            drop_last=cfg.drop_last_train_flow_batch,
            seed=cfg.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            **common_loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            **common_loader_kwargs,
        )

    val_loader = None
    if has_validation:
        val_dataset = make_dataset("validation", val_df, distilled_graph_spec_path)
        val_kwargs = dict(common_loader_kwargs)
        val_kwargs["collate_fn"] = CollateWithIndices(val_dataset)
        if cfg.enable_flow_centric_batching:
            val_batch_sampler = FlowCentricBatchSampler(
                flow_ids=val_dataset.flow_ids,
                packets_per_flow=cfg.flow_micro_packets_per_flow,
                flows_per_batch=cfg.flow_macro_flows_per_batch,
                shuffle_flows=False,
                drop_last=False,
                seed=cfg.seed,
            )
            val_loader = DataLoader(val_dataset, batch_sampler=val_batch_sampler, **val_kwargs)
        else:
            val_loader = DataLoader(
                val_dataset,
                batch_size=cfg.batch_size,
                shuffle=False,
                drop_last=False,
                **val_kwargs,
            )

    test_loader = None
    if has_test:
        test_dataset = make_dataset("test", test_df, distilled_graph_spec_path)
        test_kwargs = dict(common_loader_kwargs)
        test_kwargs["collate_fn"] = CollateWithIndices(test_dataset)
        if cfg.enable_flow_centric_batching:
            test_batch_sampler = FlowCentricBatchSampler(
                flow_ids=test_dataset.flow_ids,
                packets_per_flow=cfg.flow_micro_packets_per_flow,
                flows_per_batch=cfg.flow_macro_flows_per_batch,
                shuffle_flows=False,
                drop_last=False,
                seed=cfg.seed,
            )
            test_loader = DataLoader(test_dataset, batch_sampler=test_batch_sampler, **test_kwargs)
        else:
            test_loader = DataLoader(
                test_dataset,
                batch_size=cfg.batch_size,
                shuffle=False,
                drop_last=False,
                **test_kwargs,
            )

    graph_signatures = {"train": dataset_graph_signature(train_dataset)}
    if val_loader is not None:
        graph_signatures["validation"] = dataset_graph_signature(val_loader.dataset)
    if test_loader is not None:
        graph_signatures["test"] = dataset_graph_signature(test_loader.dataset)
    graph_hashes = {signature["sha256"] for signature in graph_signatures.values()}
    train_graph_experts = graph_signatures["train"]["experts"]
    graph_gates = {
        "same_signature_all_splits": len(graph_hashes) == 1,
        "tls_x509_absent": "tls_x509" not in train_graph_experts,
        "one_sink_per_expert": (
            all(expert["sink_count"] == 1 for expert in train_graph_experts.values())
            if cfg.enable_virtual_sink
            else all(expert["sink_count"] == 0 for expert in train_graph_experts.values())
        ),
    }
    if not all(graph_gates.values()):
        raise RuntimeError(f"PTG preflight failed: {graph_gates}")

    num_classes = int(max(2, len(label_to_id)))
    is_distilled_run = distilled_graph_spec_path is not None
    model_hidden_dim = cfg.student_hidden_dim if is_distilled_run else cfg.teacher_hidden_dim
    model_v2_kwargs = {
        "numerical_mode": cfg.numerical_mode,
        "ngi_salience_mode": cfg.ngi_salience_mode,
        "ngi_temperature": cfg.ngi_temperature,
        "flow_readout_mode": cfg.flow_readout_mode,
        "max_packets_per_flow": cfg.flow_micro_packets_per_flow,
        "prune_unused_field_embedders": bool(getattr(cfg, "prune_unused_field_embedders", False)),
    }
    model = HierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=str(vocab_path),
        num_classes=num_classes,
        expert_graph_info=train_dataset.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=model_hidden_dim,
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        expert_gate_noise_std=0.0,
        ssl_mask_semantics=cfg.ssl_mask_semantics,
        **model_v2_kwargs,
    ).to(device)

    student_init_metadata: Optional[Dict[str, Any]] = None
    if init_student_ckpt is not None and init_student_ckpt.exists() and cfg.student_init_mode == "full_channel_projection":
        if not is_distilled_run:
            raise ValueError("full_channel_projection init is only valid for distilled/student runs.")
        full_teacher_for_init = build_full_teacher_for_projection(
            cfg=cfg,
            train_dataset=train_dataset,
            vocab_path=vocab_path,
            num_classes=num_classes,
            device=device,
            ckpt_path=init_student_ckpt,
        )
        student_init_metadata = initialize_distilled_from_full_channel_projection(model, full_teacher_for_init)
        student_init_metadata["source_ckpt_path"] = str(init_student_ckpt)
        student_init_metadata["student_init_mode"] = cfg.student_init_mode
        metadata_path = Path(cfg.init_student_metadata_path) if cfg.init_student_metadata_path else (exp_dir / "student_init_projection_metadata.json")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(to_jsonable(student_init_metadata), indent=2, ensure_ascii=False), encoding="utf-8")
        student_init_metadata["metadata_path"] = str(metadata_path)
        del full_teacher_for_init
        release_memory(f"after_student_init_projection_{name}")
    elif init_student_ckpt is not None and init_student_ckpt.exists() and cfg.student_init_mode == "direct":
        obj_init = torch.load(init_student_ckpt, map_location=device)
        state_init = obj_init.get("model_state_dict", obj_init) if isinstance(obj_init, dict) else obj_init
        model.load_state_dict(state_init, strict=False)
        student_init_metadata = {
            "method": "direct_load_strict_false",
            "source_ckpt_path": str(init_student_ckpt),
            "student_init_mode": cfg.student_init_mode,
        }
    else:
        student_init_metadata = {
            "method": "random",
            "source_ckpt_path": str(init_student_ckpt) if init_student_ckpt is not None else None,
            "student_init_mode": cfg.student_init_mode,
        }

    teacher_model_a: Optional[HierarchicalMoE] = None
    teacher_model_b: Optional[HierarchicalMoE] = None
    projector: Optional[ExpertProjectorMLP] = None
    teacher_train_collate_fn = None
    need_stage_b_logits_kd = is_distilled_run and float(cfg.stage_b_kd_alpha) > 0.0
    need_stage_a_emb_distill = (
        is_distilled_run
        and cfg.enable_embedding_distill
        and teacher_stage_a_ckpt is not None
        and teacher_stage_a_ckpt.exists()
    )
    if need_stage_a_emb_distill or (
        need_stage_b_logits_kd
        and teacher_stage_b_ckpt is not None
        and teacher_stage_b_ckpt.exists()
    ):
        teacher_train_dataset = make_dataset("train", train_df, None)
        teacher_train_collate_fn = teacher_train_dataset.collate_from_index
        full_graphs = build_full_expert_graphs_for_flops(train_dataset)
        if need_stage_a_emb_distill:
            teacher_model_a = HierarchicalMoE(
                config_path=cfg.config_path,
                vocab_path=str(vocab_path),
                num_classes=num_classes,
                expert_graph_info=full_graphs,
                use_flow_features=False,
                num_flow_features=0,
                hidden_dim=cfg.teacher_hidden_dim,
                num_heads=cfg.num_heads,
                dropout_rate=cfg.dropout_rate,
                expert_gate_noise_std=0.0,
                ssl_mask_semantics=cfg.ssl_mask_semantics,
                **model_v2_kwargs,
            ).to(device)
            obj_a = torch.load(teacher_stage_a_ckpt, map_location=device)
            raw_a = obj_a.get("model_state_dict", obj_a)
            keys_a = set(teacher_model_a.state_dict().keys())
            teacher_model_a.load_state_dict(
                {k: v for k, v in raw_a.items() if (k in keys_a or ".embedding_layers." not in k)},
                strict=True,
            )
            teacher_model_a.eval()
            for p in teacher_model_a.parameters():
                p.requires_grad = False

        teacher_model_b = teacher_model_a
        if teacher_stage_b_ckpt is not None and teacher_stage_b_ckpt.exists():
            teacher_model_b = HierarchicalMoE(
                config_path=cfg.config_path,
                vocab_path=str(vocab_path),
                num_classes=num_classes,
                expert_graph_info=full_graphs,
                use_flow_features=False,
                num_flow_features=0,
                hidden_dim=cfg.teacher_hidden_dim,
                num_heads=cfg.num_heads,
                dropout_rate=cfg.dropout_rate,
                expert_gate_noise_std=0.0,
                ssl_mask_semantics=cfg.ssl_mask_semantics,
                **model_v2_kwargs,
            ).to(device)
            obj_b = torch.load(teacher_stage_b_ckpt, map_location=device)
            raw_b = obj_b.get("model_state_dict", obj_b)
            keys_b = set(teacher_model_b.state_dict().keys())
            teacher_model_b.load_state_dict(
                {k: v for k, v in raw_b.items() if (k in keys_b or ".embedding_layers." not in k)},
                strict=True,
            )
            teacher_model_b.eval()
            for p in teacher_model_b.parameters():
                p.requires_grad = False

        if cfg.enable_embedding_distill:
            teacher_experts = sorted(list(model.gnn_expert_names))
            projector = ExpertProjectorMLP(
                expert_names=teacher_experts,
                student_dim=cfg.student_hidden_dim,
                teacher_dim=cfg.teacher_hidden_dim,
            ).to(device)

    sink_meta = build_sink_metadata(train_dataset.expert_graphs, sink_name=cfg.virtual_sink_name)
    stage_a_initial_parameters = (
        clone_named_parameters(model) if cfg.enable_stage_diagnostics else None
    )
    stage_a_best_ckpt = exp_dir / "best_stage_a_val_f1.pth"
    stage_a_last_ckpt = exp_dir / "last_stage_a.pth"
    stage_a_selected_ckpt = exp_dir / "selected_stage_a.pth"
    stage_a_selection_audit = exp_dir / "stage_a_selection.json"
    external_stage_a_checkpoint = (
        Path(cfg.stage_a_checkpoint_override).resolve()
        if cfg.stage_a_checkpoint_override
        else None
    )
    three_phase_stage_a_active = bool(
        is_distilled_run
        and cfg.enable_embedding_distill
        and cfg.enable_three_phase_warmup
        and projector is not None
        and teacher_model_a is not None
    )
    if external_stage_a_checkpoint is not None and cfg.stage_a_resume_checkpoint_path:
        raise ValueError(
            "stage_a_checkpoint_override and stage_a_resume_checkpoint_path are mutually exclusive"
        )
    if cfg.stage_a_resume_checkpoint_path and three_phase_stage_a_active:
        raise ValueError(
            "stage_a_resume_checkpoint_path currently supports single-phase Stage A only"
        )
    stage_a_runtime_kwargs = {
        "empty_cache_every_n_epochs": cfg.stage_a_empty_cache_every_n_epochs,
        "checkpoint_every_n_epochs": cfg.stage_a_checkpoint_every_n_epochs,
        "keep_recent_checkpoints": cfg.stage_a_keep_recent_checkpoints,
        "periodic_checkpoint_dir": exp_dir,
        "resume_checkpoint_path": (
            Path(cfg.stage_a_resume_checkpoint_path)
            if cfg.stage_a_resume_checkpoint_path
            else None
        ),
        "memory_guard_enabled": cfg.stage_a_memory_guard_enabled,
        "reserved_memory_limit_ratio": cfg.stage_a_reserved_memory_limit_ratio,
        "allocated_memory_limit_ratio": cfg.stage_a_allocated_memory_limit_ratio,
        "memory_growth_warmup_steps": cfg.stage_a_memory_growth_warmup_steps,
        "memory_growth_window_steps": cfg.stage_a_memory_growth_window_steps,
        "max_allocated_growth_bytes": cfg.stage_a_max_allocated_growth_bytes,
        "max_reserved_growth_bytes": cfg.stage_a_max_reserved_growth_bytes,
        "post_cleanup_reserved_limit_bytes": cfg.stage_a_post_cleanup_reserved_limit_bytes,
        "heartbeat_every_n_steps": cfg.stage_a_heartbeat_every_n_steps,
        "batch_stall_factor": cfg.stage_a_batch_stall_factor,
        "minimum_stall_seconds": cfg.stage_a_minimum_stall_seconds,
        "profile_warmup_steps": cfg.stage_a_profile_warmup_steps,
        "profile_measured_steps": cfg.stage_a_profile_measured_steps,
        "augmentation_copy_mode": cfg.stage_a_augmentation_copy_mode,
        "no_decay_gates": cfg.optimizer_no_decay_gates,
    }

    if external_stage_a_checkpoint is not None:
        if not external_stage_a_checkpoint.is_file():
            raise FileNotFoundError(
                f"Stage A checkpoint override not found: {external_stage_a_checkpoint}"
            )
        external_payload = torch.load(
            external_stage_a_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        external_state = external_payload.get("model_state_dict")
        if not isinstance(external_state, Mapping):
            raise ValueError("Stage A checkpoint override has no model_state_dict")
        source_config = dict(
            external_payload.get("experiment_metadata", {}).get("config", {})
        )
        compatibility_fields = (
            "dataset_name",
            "include_field_names",
            "include_label_names",
            "student_hidden_dim",
            "num_heads",
            "flow_micro_packets_per_flow",
            "enabled_layers",
            "use_ip_address",
            "use_mac_address",
            "use_port",
            "enable_virtual_sink",
            "virtual_sink_name",
            "drop_field_names",
        )
        mismatches = []
        current_config = asdict(cfg)
        for field_name in compatibility_fields:
            if field_name not in source_config:
                continue
            source_value = to_jsonable(source_config[field_name])
            current_value = to_jsonable(current_config[field_name])
            if source_value != current_value:
                mismatches.append(field_name)
        if mismatches:
            raise ValueError(
                "Stage A checkpoint override is incompatible with current config: "
                + ", ".join(mismatches)
            )
        keys_m = set(model.state_dict().keys())
        filtered_ext = {
            k: v
            for k, v in external_state.items()
            if (k in keys_m or ".embedding_layers." not in k)
        }
        model.load_state_dict(filtered_ext, strict=True)
        torch.save(
            {**external_payload, "model_state_dict": model.state_dict()},
            stage_a_selected_ckpt,
        )
        external_state_hash = state_dict_sha256(model.state_dict())
        external_audit = {
            "selection_policy": "external_frozen_checkpoint",
            "selected_epoch": external_payload.get("epoch"),
            "selected_state_dict_sha256": external_state_hash,
            "source_checkpoint": file_fingerprint(external_stage_a_checkpoint),
            "source_checkpoint_kind": external_payload.get("checkpoint_kind"),
        }
        stage_a_selection_audit.write_text(
            json.dumps(to_jsonable(external_audit), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        stage_a_info = {
            "mode": "external_frozen_checkpoint",
            "history": [],
            "best_epoch": None,
            "best_val_f1_macro": None,
            "selected_epoch": external_payload.get("epoch"),
            "selection_policy": "external_frozen_checkpoint",
            "selection_audit": external_audit,
            "elapsed_seconds": 0.0,
            "completed_steps": 0,
            "steps_per_second": None,
            "source_checkpoint": file_fingerprint(external_stage_a_checkpoint),
        }
        del external_payload, external_state
    elif three_phase_stage_a_active:
        # A1: student self-warmup (no teacher, no emb distill).
        set_requires_grad(model, True)
        set_requires_grad(projector, False)
        a1 = train_ssl_stage_a(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            sink_meta=sink_meta,
            device=device,
            num_classes=num_classes,
            epochs=cfg.warmup_epochs_self,
            lr=cfg.stage_a_lr,
            weight_decay=cfg.stage_a_weight_decay,
            exp_tag=f"{name.upper()}-A1",
            eval_every_n_epochs=cfg.eval_every_n_epochs,
            temperature=cfg.temperature,
            lambda_inst=cfg.lambda_inst,
            lambda_layer=(cfg.lambda_layer if cfg.self_use_layer_loss else 0.0),
            enable_layer_consistency=(cfg.enable_layer_consistency and cfg.self_use_layer_loss),
            mask_ratio=cfg.mask_ratio,
            enable_sink_edge_drop=cfg.enable_sink_edge_drop,
            sink_drop_prob=cfg.sink_drop_prob,
            flow_pool_mode=cfg.flow_pool_mode,
            teacher_model=None,
            projector=None,
            lambda_emb=0.0,
            best_ckpt_path=(exp_dir / "best_stage_a1_val_f1.pth"),
            last_ckpt_path=(exp_dir / "last_stage_a1.pth"),
            teacher_collate_fn=teacher_train_collate_fn,
            drop_field_names=list(cfg.drop_field_names),
            checkpoint_metadata={**experiment_metadata, "training_stage": "stage_a1"},
            selection_policy=cfg.stage_a_selection_policy,
            selected_ckpt_path=(exp_dir / "selected_stage_a1.pth"),
            selection_audit_path=(exp_dir / "stage_a1_selection.json"),
            ssl_objective_version=cfg.ssl_objective_version,
            layer_consistency_mode=cfg.layer_consistency_mode,
            layer_min_valid_flows=cfg.layer_min_valid_flows,
            ssl_mask_semantics=cfg.ssl_mask_semantics,
            layer_consistency_pairs=(
                cfg.stage_a_layer_pairs if cfg.self_use_layer_loss else None
            ),
            enable_diagnostics=cfg.enable_stage_diagnostics,
            gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
            gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
            tcp_anchor_weight=cfg.tcp_anchor_stage_a_weight,
            enable_tcp_anchor_telemetry=cfg.enable_tcp_anchor_telemetry,
            tcp_anchor_packets_per_flow=cfg.flow_micro_packets_per_flow,
            tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
            tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
            tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
            tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
            tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
            tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
            tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
            tcp_anchor_start_epoch=cfg.tcp_anchor_stage_a_start_epoch,
            tcp_anchor_warmup_epochs=cfg.tcp_anchor_stage_a_warmup_epochs,
            training_precision=cfg.stage_a_training_precision,
            optimizer_impl=cfg.stage_a_optimizer_impl,
            concat_two_ssl_views=cfg.stage_a_concat_ssl_views,
            telemetry_every_n_epochs=cfg.stage_a_telemetry_every_n_epochs,
            telemetry_batches_per_epoch=cfg.stage_a_telemetry_batches_per_epoch,
            gradient_accumulation_steps=working_set["gradient_accumulation_steps"],
            **stage_a_runtime_kwargs,
        )
        # A2: projection alignment (freeze student backbone; train projector only with emb loss).
        set_requires_grad(model, False)
        set_requires_grad(projector, True)
        a2 = train_ssl_stage_a(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            sink_meta=sink_meta,
            device=device,
            num_classes=num_classes,
            epochs=cfg.warmup_epochs_proj,
            lr=(cfg.stage_a_lr * float(cfg.stage_a2_lr_factor)),
            weight_decay=cfg.stage_a_weight_decay,
            exp_tag=f"{name.upper()}-A2",
            eval_every_n_epochs=cfg.eval_every_n_epochs,
            temperature=cfg.temperature,
            lambda_inst=0.0,
            lambda_layer=0.0,
            enable_layer_consistency=False,
            mask_ratio=cfg.mask_ratio,
            enable_sink_edge_drop=cfg.enable_sink_edge_drop,
            sink_drop_prob=cfg.sink_drop_prob,
            flow_pool_mode=cfg.flow_pool_mode,
            teacher_model=teacher_model_a,
            projector=projector,
            lambda_emb=1.0,
            best_ckpt_path=(exp_dir / "best_stage_a2_val_f1.pth"),
            last_ckpt_path=(exp_dir / "last_stage_a2.pth"),
            teacher_collate_fn=teacher_train_collate_fn,
            drop_field_names=list(cfg.drop_field_names),
            checkpoint_metadata={**experiment_metadata, "training_stage": "stage_a2"},
            selection_policy=cfg.stage_a_selection_policy,
            selected_ckpt_path=(exp_dir / "selected_stage_a2.pth"),
            selection_audit_path=(exp_dir / "stage_a2_selection.json"),
            ssl_objective_version=cfg.ssl_objective_version,
            layer_consistency_mode=cfg.layer_consistency_mode,
            layer_min_valid_flows=cfg.layer_min_valid_flows,
            ssl_mask_semantics=cfg.ssl_mask_semantics,
            layer_consistency_pairs=None,
            enable_diagnostics=cfg.enable_stage_diagnostics,
            gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
            gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
            tcp_anchor_weight=0.0,
            enable_tcp_anchor_telemetry=False,
            tcp_anchor_packets_per_flow=cfg.flow_micro_packets_per_flow,
            tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
            tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
            tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
            tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
            tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
            tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
            tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
            tcp_anchor_start_epoch=cfg.tcp_anchor_stage_a_start_epoch,
            tcp_anchor_warmup_epochs=cfg.tcp_anchor_stage_a_warmup_epochs,
            training_precision=cfg.stage_a_training_precision,
            optimizer_impl=cfg.stage_a_optimizer_impl,
            concat_two_ssl_views=cfg.stage_a_concat_ssl_views,
            telemetry_every_n_epochs=cfg.stage_a_telemetry_every_n_epochs,
            telemetry_batches_per_epoch=cfg.stage_a_telemetry_batches_per_epoch,
            gradient_accumulation_steps=working_set["gradient_accumulation_steps"],
            **stage_a_runtime_kwargs,
        )
        # A3: joint distillation (unfreeze all).
        set_requires_grad(model, True)
        set_requires_grad(projector, True)
        a3 = train_ssl_stage_a(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            sink_meta=sink_meta,
            device=device,
            num_classes=num_classes,
            epochs=cfg.joint_distill_epochs,
            lr=cfg.stage_a_lr,
            weight_decay=cfg.stage_a_weight_decay,
            exp_tag=f"{name.upper()}-A3",
            eval_every_n_epochs=cfg.eval_every_n_epochs,
            temperature=cfg.temperature,
            lambda_inst=cfg.lambda_inst,
            lambda_layer=cfg.lambda_layer,
            enable_layer_consistency=cfg.enable_layer_consistency,
            mask_ratio=cfg.mask_ratio,
            enable_sink_edge_drop=cfg.enable_sink_edge_drop,
            sink_drop_prob=cfg.sink_drop_prob,
            flow_pool_mode=cfg.flow_pool_mode,
            teacher_model=teacher_model_a,
            projector=projector,
            lambda_emb=(cfg.lambda_emb_stage_a3 if cfg.lambda_emb_stage_a3 is not None else cfg.lambda_emb_stage_a),
            best_ckpt_path=stage_a_best_ckpt,
            last_ckpt_path=stage_a_last_ckpt,
            teacher_collate_fn=teacher_train_collate_fn,
            drop_field_names=list(cfg.drop_field_names),
            checkpoint_metadata={**experiment_metadata, "training_stage": "stage_a3"},
            selection_policy=cfg.stage_a_selection_policy,
            selected_ckpt_path=stage_a_selected_ckpt,
            selection_audit_path=stage_a_selection_audit,
            ssl_objective_version=cfg.ssl_objective_version,
            layer_consistency_mode=cfg.layer_consistency_mode,
            layer_min_valid_flows=cfg.layer_min_valid_flows,
            ssl_mask_semantics=cfg.ssl_mask_semantics,
            layer_consistency_pairs=cfg.stage_a_layer_pairs,
            enable_diagnostics=cfg.enable_stage_diagnostics,
            gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
            gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
            tcp_anchor_weight=cfg.tcp_anchor_stage_a_weight,
            enable_tcp_anchor_telemetry=cfg.enable_tcp_anchor_telemetry,
            tcp_anchor_packets_per_flow=cfg.flow_micro_packets_per_flow,
            tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
            tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
            tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
            tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
            tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
            tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
            tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
            tcp_anchor_start_epoch=cfg.tcp_anchor_stage_a_start_epoch,
            tcp_anchor_warmup_epochs=cfg.tcp_anchor_stage_a_warmup_epochs,
            training_precision=cfg.stage_a_training_precision,
            optimizer_impl=cfg.stage_a_optimizer_impl,
            concat_two_ssl_views=cfg.stage_a_concat_ssl_views,
            telemetry_every_n_epochs=cfg.stage_a_telemetry_every_n_epochs,
            telemetry_batches_per_epoch=cfg.stage_a_telemetry_batches_per_epoch,
            gradient_accumulation_steps=working_set["gradient_accumulation_steps"],
            **stage_a_runtime_kwargs,
        )
        stage_a_info = {
            "mode": "three_phase",
            "phase_a1_self": a1,
            "phase_a2_projection": a2,
            "phase_a3_joint": a3,
            "best_epoch": a3.get("best_epoch", None),
            "best_val_f1_macro": a3.get("best_val_f1_macro", None),
            "selected_epoch": a3.get("selected_epoch", None),
            "selection_policy": a3.get("selection_policy", None),
            "selection_audit": a3.get("selection_audit", None),
        }
    else:
        set_requires_grad(model, True)
        set_requires_grad(projector, True)
        stage_a_info = train_ssl_stage_a(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            sink_meta=sink_meta,
            device=device,
            num_classes=num_classes,
            epochs=cfg.stage_a_epochs,
            lr=cfg.stage_a_lr,
            weight_decay=cfg.stage_a_weight_decay,
            exp_tag=f"{name.upper()}-A",
            eval_every_n_epochs=cfg.eval_every_n_epochs,
            temperature=cfg.temperature,
            lambda_inst=cfg.lambda_inst,
            lambda_layer=cfg.lambda_layer,
            enable_layer_consistency=cfg.enable_layer_consistency,
            mask_ratio=cfg.mask_ratio,
            enable_sink_edge_drop=cfg.enable_sink_edge_drop,
            sink_drop_prob=cfg.sink_drop_prob,
            flow_pool_mode=cfg.flow_pool_mode,
            teacher_model=teacher_model_a,
            projector=projector,
            lambda_emb=(cfg.lambda_emb_stage_a if (is_distilled_run and cfg.enable_embedding_distill) else 0.0),
            best_ckpt_path=stage_a_best_ckpt,
            last_ckpt_path=stage_a_last_ckpt,
            teacher_collate_fn=teacher_train_collate_fn,
            drop_field_names=list(cfg.drop_field_names),
            checkpoint_metadata={**experiment_metadata, "training_stage": "stage_a"},
            selection_policy=cfg.stage_a_selection_policy,
            selected_ckpt_path=stage_a_selected_ckpt,
            selection_audit_path=stage_a_selection_audit,
            ssl_objective_version=cfg.ssl_objective_version,
            layer_consistency_mode=cfg.layer_consistency_mode,
            layer_min_valid_flows=cfg.layer_min_valid_flows,
            ssl_mask_semantics=cfg.ssl_mask_semantics,
            layer_consistency_pairs=cfg.stage_a_layer_pairs,
            enable_diagnostics=cfg.enable_stage_diagnostics,
            gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
            gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
            tcp_anchor_weight=cfg.tcp_anchor_stage_a_weight,
            enable_tcp_anchor_telemetry=cfg.enable_tcp_anchor_telemetry,
            tcp_anchor_packets_per_flow=cfg.flow_micro_packets_per_flow,
            tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
            tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
            tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
            tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
            tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
            tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
            tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
            tcp_anchor_start_epoch=cfg.tcp_anchor_stage_a_start_epoch,
            tcp_anchor_warmup_epochs=cfg.tcp_anchor_stage_a_warmup_epochs,
            training_precision=cfg.stage_a_training_precision,
            optimizer_impl=cfg.stage_a_optimizer_impl,
            concat_two_ssl_views=cfg.stage_a_concat_ssl_views,
            telemetry_every_n_epochs=cfg.stage_a_telemetry_every_n_epochs,
            telemetry_batches_per_epoch=cfg.stage_a_telemetry_batches_per_epoch,
            gradient_accumulation_steps=working_set["gradient_accumulation_steps"],
            **stage_a_runtime_kwargs,
        )

    stage_a_history = stage_a_info.get("history")
    if stage_a_history is None and stage_a_info.get("mode") == "three_phase":
        stage_a_history = stage_a_info.get("phase_a3_joint", {}).get("history", [])
    stage_a_history_path = exp_dir / "stage_a_history.csv"
    pd.DataFrame(stage_a_history or []).to_csv(
        stage_a_history_path,
        index=False,
        encoding="utf-8-sig",
    )

    stage_b_best_ckpt = exp_dir / "best_stage_b_val_f1.pth"
    stage_b_last_ckpt = exp_dir / "last_stage_b.pth"
    stage_a_selected_fingerprint = file_fingerprint(stage_a_selected_ckpt)
    if stage_a_selected_fingerprint is None:
        raise RuntimeError(
            f"selected Stage A checkpoint is missing before Stage B: {stage_a_selected_ckpt}"
        )
    selected_stage_a_obj = torch.load(
        stage_a_selected_ckpt,
        map_location=device,
        weights_only=False,
    )
    selected_state_hash = state_dict_sha256(selected_stage_a_obj["model_state_dict"])
    model.load_state_dict(selected_stage_a_obj["model_state_dict"], strict=True)
    loaded_state_hash = state_dict_sha256(model.state_dict())
    if selected_state_hash != loaded_state_hash:
        raise RuntimeError("Stage B model parameters differ from the selected Stage A state")
    needs_stage_b_reference = bool(
        cfg.enable_stage_diagnostics
        or int(cfg.stage_b_record_group_drift_every_n_epochs) > 0
        or float(cfg.stage_b_l2_sp_weight) > 0.0
        or float(cfg.stage_b_shared_l2_sp_weight) > 0.0
        or float(cfg.stage_b_route_anchor_weight) > 0.0
    )
    stage_a_selected_parameters = (
        clone_named_parameters(model) if needs_stage_b_reference else None
    )
    if stage_a_initial_parameters is not None:
        stage_a_info["parameter_drift_from_initial"] = relative_parameter_drift(
            model,
            stage_a_initial_parameters,
        )
    selection_audit = json.loads(
        stage_a_selection_audit.read_text(encoding="utf-8")
    )
    selection_audit["stage_b_loaded_checkpoint"] = stage_a_selected_fingerprint
    selection_audit["stage_b_loaded_state_dict_sha256"] = loaded_state_hash
    selection_audit["stage_b_reload_verified"] = (
        selected_state_hash == loaded_state_hash
        and selection_audit.get("selected_state_dict_sha256") == loaded_state_hash
    )
    stage_a_selection_audit.write_text(
        json.dumps(to_jsonable(selection_audit), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    stage_a_info["selection_audit"] = selection_audit
    class_alpha_tensor: Optional[torch.Tensor] = None
    if str(cfg.flow_loss_mode).strip().lower() == "class_balanced_focal":
        class_alpha_tensor = ClassBalancedFocalLoss.compute_alpha_from_flow_labels(
            train_dataset.flow_ids,
            train_dataset.labels,
            num_classes,
        )
    stage_b_info = train_supervised_flow_stage_b(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
        epochs=cfg.stage_b_epochs,
        lr=cfg.stage_b_lr,
        weight_decay=cfg.stage_b_weight_decay,
        exp_tag=f"{name.upper()}-B",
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
        stage_a_reference_parameters=stage_a_selected_parameters,
        eval_every_n_epochs=cfg.eval_every_n_epochs,
        teacher_model=teacher_model_b,
        projector=projector,
        lambda_emb=(cfg.lambda_emb_stage_b if (is_distilled_run and cfg.enable_embedding_distill) else 0.0),
        best_ckpt_path=stage_b_best_ckpt,
        last_ckpt_path=stage_b_last_ckpt,
        teacher_collate_fn=teacher_train_collate_fn,
        drop_field_names=list(cfg.drop_field_names),
        checkpoint_metadata={
            **experiment_metadata,
            "training_stage": "stage_b",
            "stage_a_selection_policy": cfg.stage_a_selection_policy,
            "stage_a_selected_checkpoint": stage_a_selected_fingerprint,
            "ssl_objective_version": cfg.ssl_objective_version,
        },
        enable_diagnostics=cfg.enable_stage_diagnostics,
        gradient_diagnostics_every_n_epochs=cfg.gradient_diagnostics_every_n_epochs,
        gradient_diagnostics_batches=cfg.gradient_diagnostics_batches,
        tcp_anchor_weight=cfg.tcp_anchor_stage_b_weight,
        enable_tcp_anchor_telemetry=cfg.enable_tcp_anchor_telemetry,
        tcp_anchor_packets_per_flow=cfg.flow_micro_packets_per_flow,
        tcp_anchor_position_bin_edges=cfg.tcp_anchor_position_bin_edges,
        tcp_anchor_record_budgets=cfg.tcp_anchor_record_budgets,
        tcp_anchor_handshake_budgets=cfg.tcp_anchor_handshake_budgets,
        tcp_anchor_total_budgets=cfg.tcp_anchor_total_budgets,
        tcp_anchor_total_weight=cfg.tcp_anchor_total_weight,
        tcp_anchor_loss_mode=cfg.tcp_anchor_loss_mode,
        tcp_anchor_telemetry_mode=cfg.tcp_anchor_telemetry_mode,
        tcp_anchor_start_epoch=cfg.tcp_anchor_stage_b_start_epoch,
        tcp_anchor_warmup_epochs=cfg.tcp_anchor_stage_b_warmup_epochs,
        optimizer_impl=cfg.stage_a_optimizer_impl,
        profile_warmup_steps=cfg.stage_b_profile_warmup_steps,
        profile_measured_steps=cfg.stage_b_profile_measured_steps,
        kd_alpha=(cfg.stage_b_kd_alpha if is_distilled_run else 0.0),
        kd_temperature=cfg.stage_b_kd_temperature,
        no_decay_gates=cfg.optimizer_no_decay_gates,
        field_gate_entropy_weight=cfg.field_gate_entropy_weight,
        router_z_weight=cfg.router_z_weight,
        router_floor_weight=cfg.router_floor_weight,
        router_floor_tau=cfg.router_floor_tau,
        flow_loss_mode=cfg.flow_loss_mode,
        focal_gamma=cfg.focal_gamma,
        class_alpha=class_alpha_tensor,
        informative_packet_aux_weight=cfg.informative_packet_aux_weight,
    )
    if stage_a_selected_parameters is not None:
        stage_b_info["parameter_drift_from_stage_a"] = relative_parameter_drift(
            model,
            stage_a_selected_parameters,
        )

    test_metrics = None
    test_cm_path = None
    test_per_class_path = None
    if test_loader is not None:
        test_metrics, test_cm = evaluate_flow_with_cm(
            model,
            test_loader,
            device,
            num_classes,
            exp_tag=name.upper(),
            drop_field_names=list(cfg.drop_field_names),
        )
        test_cm_path = exp_dir / "test_confusion_matrix.csv"
        pd.DataFrame(test_cm.numpy()).to_csv(test_cm_path, index=False, header=False)
        per_class = calculate_per_class_metrics(test_cm)
        id_to_label = {int(index): str(label) for label, index in label_to_id.items()}
        test_per_class_path = exp_dir / "test_per_class_metrics.csv"
        pd.DataFrame(
            {
                "label_id": list(range(num_classes)),
                "label": [id_to_label.get(index, str(index)) for index in range(num_classes)],
                "precision": per_class["precision"].cpu().numpy(),
                "recall": per_class["recall"].cpu().numpy(),
                "f1": per_class["f1"].cpu().numpy(),
                "support": per_class["support"].cpu().numpy(),
            }
        ).to_csv(test_per_class_path, index=False, encoding="utf-8-sig")

    params = count_parameters(model)
    if cfg.enable_flow_centric_batching:
        packets_per_batch_assumed = int(cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch)
    else:
        packets_per_batch_assumed = int(cfg.batch_size)
    current_graphs = train_dataset.expert_graphs
    full_graphs = build_full_expert_graphs_for_flops(train_dataset)
    flops_current = estimate_hierarchical_moe_flops(
        expert_graphs=current_graphs,
        hidden_dim=model_hidden_dim,
        num_heads=cfg.num_heads,
        packets_per_batch=packets_per_batch_assumed,
        train_multiplier=3.0,
    )
    flops_full = estimate_hierarchical_moe_flops(
        expert_graphs=full_graphs,
        hidden_dim=cfg.teacher_hidden_dim,
        num_heads=cfg.num_heads,
        packets_per_batch=packets_per_batch_assumed,
        train_multiplier=3.0,
    )
    model_scope = {
        "active_experts": sorted(str(name) for name in current_graphs),
        "enabled_layers": [str(name) for name in cfg.enabled_layers],
        "drop_field_names": [str(name) for name in cfg.drop_field_names],
        "use_ip_address": bool(cfg.use_ip_address),
        "use_mac_address": bool(cfg.use_mac_address),
        "use_port": bool(cfg.use_port),
        "virtual_sink": {
            "enabled": bool(cfg.enable_virtual_sink),
            "name": str(cfg.virtual_sink_name),
        },
        "flow_evaluation": {
            "enabled": bool(cfg.enable_flow_centric_batching),
            "pool_mode": str(cfg.flow_pool_mode),
            "packets_per_flow": int(cfg.flow_micro_packets_per_flow),
            "flows_per_batch": int(cfg.flow_macro_flows_per_batch),
        },
        "graph_gates": graph_gates,
        "graph_signatures": graph_signatures,
    }

    result = {
        "experiment_name": name,
        "created_at": experiment_metadata["created_at"],
        "config": experiment_metadata["config"],
        "dataset_fingerprint": dataset_fingerprint,
        "schema_drop_meta": schema_drop_meta,
        "code_fingerprint": code_fingerprint,
        "field_config_fingerprint": experiment_metadata["field_config_fingerprint"],
        "vocabulary_fingerprint": experiment_metadata["vocabulary_fingerprint"],
        "data_quality_audit_fingerprint": experiment_metadata["data_quality_audit_fingerprint"],
        "split_manifest_fingerprint": experiment_metadata["split_manifest_fingerprint"],
        "data_quality_gates": data_quality_audit.get("gates") if data_quality_audit else None,
        "model_scope": model_scope,
        "distilled_graph_spec_fingerprint": experiment_metadata["distilled_graph_spec_fingerprint"],
        "distilled_graph_spec_path": distilled_graph_spec_path,
        "hidden_dim_used": int(model_hidden_dim),
        "num_classes": num_classes,
        "steps_per_epoch": int(len(train_loader)),
        "dynamic_working_set": working_set,
        "params": params,
        "params_projector": count_parameters(projector) if projector is not None else None,
        "flops_current": flops_current,
        "flops_baseline_full": flops_full,
        "stage_a_info": stage_a_info,
        "stage_b_info": stage_b_info,
        "test_metrics": test_metrics,
        "test_confusion_matrix_csv": str(test_cm_path) if test_cm_path is not None else None,
        "test_per_class_metrics_csv": (
            str(test_per_class_path) if test_per_class_path is not None else None
        ),
        "checkpoints": {
            "best_stage_a_val_f1": str(stage_a_best_ckpt),
            "last_stage_a": str(stage_a_last_ckpt),
            "selected_stage_a": str(stage_a_selected_ckpt),
            "stage_a_selection_audit": str(stage_a_selection_audit),
            "stage_a_history": str(stage_a_history_path),
            "best_stage_b_val_f1": str(stage_b_best_ckpt),
            "last_stage_b": str(stage_b_last_ckpt),
        },
        "teacher_ckpts_used": {
            "stage_a": str(teacher_stage_a_ckpt) if teacher_stage_a_ckpt is not None else None,
            "stage_b": str(teacher_stage_b_ckpt) if teacher_stage_b_ckpt is not None else None,
        },
        "student_init": student_init_metadata,
    }

    # Export NGI-like feature importance report for downstream PTG-d spec generation.
    ngi_csv_path = None
    try:
        if hasattr(model, "get_feature_importance"):
            importance_reports_dict = model.get_feature_importance()
            rows = []
            for expert_name, expert_df in importance_reports_dict.items():
                tmp = expert_df.copy()
                tmp["expert_name"] = expert_name
                base_cols = ["expert_name", "feature_name", "importance_score"]
                if set(base_cols).issubset(set(tmp.columns)):
                    extra_cols = [c for c in tmp.columns if c not in base_cols]
                    rows.append(tmp[base_cols + extra_cols])
            if rows:
                ngi_df = pd.concat(rows, axis=0, ignore_index=True)
                ngi_csv_path = exp_dir / f"{cfg.dataset_name}_ssl_feature_importance_report.csv"
                ngi_df.to_csv(ngi_csv_path, index=False)
    except Exception:
        ngi_csv_path = None
    result["ngi_feature_importance_csv"] = str(ngi_csv_path) if ngi_csv_path is not None else None

    with (exp_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(result), f, indent=2, ensure_ascii=False)
    manifest = {
        "experiment_name": name,
        "created_at": experiment_metadata["created_at"],
        "config": experiment_metadata["config"],
        "dataset_fingerprint": dataset_fingerprint,
        "schema_drop_meta": schema_drop_meta,
        "code_fingerprint": code_fingerprint,
        "field_config_fingerprint": experiment_metadata["field_config_fingerprint"],
        "vocabulary_fingerprint": experiment_metadata["vocabulary_fingerprint"],
        "data_quality_audit_fingerprint": experiment_metadata["data_quality_audit_fingerprint"],
        "split_manifest_fingerprint": experiment_metadata["split_manifest_fingerprint"],
        "data_quality_gates": data_quality_audit.get("gates") if data_quality_audit else None,
        "model_scope": model_scope,
        "distilled_graph_spec_path": distilled_graph_spec_path,
        "distilled_graph_spec_fingerprint": experiment_metadata["distilled_graph_spec_fingerprint"],
        "best_epochs": {
            "stage_a": stage_a_info.get("best_epoch", None),
            "stage_b": stage_b_info.get("best_epoch", None),
        },
        "checkpoints": result["checkpoints"],
        "teacher_ckpts_used": result["teacher_ckpts_used"],
        "student_init": student_init_metadata,
    }
    with (exp_dir / "experiment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(manifest), f, indent=2, ensure_ascii=False)

    # Long ablation/E2E runs call this function repeatedly; release large datasets,
    # loaders, model weights, and CUDA cache before the next phase starts.
    try:
        del model
    except Exception:
        pass
    if "teacher_model_b" in locals() and teacher_model_b is not None and teacher_model_b is not teacher_model_a:
        try:
            del teacher_model_b
        except Exception:
            pass
    if "teacher_model_a" in locals() and teacher_model_a is not None:
        try:
            del teacher_model_a
        except Exception:
            pass
    projector = None
    train_loader = None
    val_loader = None
    test_loader = None
    train_dataset = None
    if "val_dataset" in locals():
        val_dataset = None
    if "test_dataset" in locals():
        test_dataset = None
    if "teacher_train_dataset" in locals():
        teacher_train_dataset = None
    train_df_raw = None
    val_df_raw = None
    test_df_raw = None
    train_df_effective = None
    val_df_effective = None
    test_df_effective = None
    train_df = None
    val_df = None
    test_df = None
    release_memory(f"after_run_single_experiment_{name}")

    return result


def build_comparison(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_name = {r["experiment_name"]: r for r in results}
    if "full" not in by_name or "distilled" not in by_name:
        return {"error": "missing full/distilled results", "results": by_name}

    full = by_name["full"]
    distilled = by_name["distilled"]

    def safe_ratio(a: float, b: float) -> Optional[float]:
        if b == 0:
            return None
        return float(a) / float(b)

    comp = {
        "ratio_distilled_vs_full": {
            "params_total": safe_ratio(distilled["params"]["total"], full["params"]["total"]),
            "params_trainable": safe_ratio(distilled["params"]["trainable"], full["params"]["trainable"]),
            "forward_flops_per_batch": safe_ratio(
                distilled["flops_current"]["forward_flops_per_batch"],
                full["flops_current"]["forward_flops_per_batch"],
            ),
            "train_flops_per_batch": safe_ratio(
                distilled["flops_current"]["train_flops_per_batch"],
                full["flops_current"]["train_flops_per_batch"],
            ),
        },
        "speedup_estimate": {
            "infer": safe_ratio(
                full["flops_current"]["forward_flops_per_batch"],
                distilled["flops_current"]["forward_flops_per_batch"],
            ),
            "train": safe_ratio(
                full["flops_current"]["train_flops_per_batch"],
                distilled["flops_current"]["train_flops_per_batch"],
            ),
        },
        "metrics_delta_distilled_minus_full": None,
    }

    if full.get("test_metrics") and distilled.get("test_metrics"):
        keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "loss"]
        delta = {}
        for k in keys:
            if k in full["test_metrics"] and k in distilled["test_metrics"]:
                delta[k] = float(distilled["test_metrics"][k]) - float(full["test_metrics"][k])
        comp["metrics_delta_distilled_minus_full"] = delta

    return comp


def main() -> None:
    cfg = make_run_config_from_user_settings(USER_SETTINGS)
    set_seed(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    distilled_spec = USER_SETTINGS.get("distilled_spec_path", None)
    if distilled_spec is None:
        distilled_spec = os.path.join(
            "..", "Res", "distilled_ptg", cfg.dataset_name,
            f"{cfg.dataset_name}_ptgd_topk5_plusk_noroot_sink.json",
        )

    experiments: List[Dict[str, Optional[str]]] = []
    if bool(USER_SETTINGS.get("run_full", True)):
        experiments.append({
            "name": str(USER_SETTINGS.get("full_experiment_name", "full")),
            "distilled_graph_spec_path": None,
        })
    if bool(USER_SETTINGS.get("run_distilled", True)):
        experiments.append({
            "name": str(USER_SETTINGS.get("distilled_experiment_name", "distilled")),
            "distilled_graph_spec_path": str(distilled_spec),
        })

    if not experiments:
        raise RuntimeError("No experiment is enabled. Set run_full and/or run_distilled to True in USER_SETTINGS.")

    output_root = Path(str(USER_SETTINGS.get("output_root", "./outputs")))
    save_root = output_root / cfg.dataset_name / "distill_comparison" / datetime.now().strftime("%Y%m%d_%H%M%S")
    save_root.mkdir(parents=True, exist_ok=True)

    with (save_root / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "resolved_config": asdict(cfg),
                "user_settings": USER_SETTINGS,
                "resolved_distilled_spec": distilled_spec,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    results = []
    full_stage_a_ckpt: Optional[Path] = None
    full_stage_b_ckpt: Optional[Path] = None
    for exp in experiments:
        print(f"[Run] {exp['name']} | distilled_graph_spec_path={exp['distilled_graph_spec_path']}")
        use_teacher_a = full_stage_a_ckpt if exp["distilled_graph_spec_path"] is not None else None
        use_teacher_b = full_stage_b_ckpt if exp["distilled_graph_spec_path"] is not None else None
        result = run_single_experiment(
            name=exp["name"],
            distilled_graph_spec_path=exp["distilled_graph_spec_path"],
            cfg=cfg,
            out_dir=save_root,
            device=device,
            teacher_stage_a_ckpt=use_teacher_a,
            teacher_stage_b_ckpt=use_teacher_b,
        )
        results.append(result)
        if exp["distilled_graph_spec_path"] is None:
            ckpt_info = result.get("checkpoints", {})
            a_path = ckpt_info.get("best_stage_a_val_f1", None)
            b_path = ckpt_info.get("best_stage_b_val_f1", None)
            if a_path:
                full_stage_a_ckpt = Path(a_path)
            if b_path:
                full_stage_b_ckpt = Path(b_path)

    comparison = build_comparison(results)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "results": results,
        "comparison": comparison,
    }

    with (save_root / "comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, ensure_ascii=False)

    print("[Done] comparison saved:", save_root / "comparison_summary.json")


if __name__ == "__main__":
    main()
