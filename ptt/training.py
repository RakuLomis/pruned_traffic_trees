from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import importlib.metadata
import gc
import json
import os
import platform
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.ProtocolTreeGAttention_le import HierarchicalMoE
from utils.data_loader_ptga_le import GNNTrafficDataset
from utils.dataframe_tools import protocol_tree, add_root_layer
from utils.flow_batch_components import (
    FlowCentricBatchSampler,
    aggregate_logits_by_flow_tensor,
)
from utils.metrics import calculate_metrics
from utils.ssl_augment import (
    apply_node_feature_mask,
    apply_sink_edge_dropout,
    build_sink_metadata,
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
    for name, expert_fields in dataset.expert_definitions.items():
        real_nodes_for_expert = sorted(list(expert_fields.intersection(dataset.physical_fields)))
        if not real_nodes_for_expert:
            continue

        if dataset.backbone_mode == "expert_local":
            ptree = protocol_tree(real_nodes_for_expert, list_layers=None, logical_tree=True)
        else:
            ptree = protocol_tree(real_nodes_for_expert, list_layers=["eth", "ip", "tcp", "tls"], logical_tree=True)
        add_root_layer(ptree, mode="protocol_only")

        ptree_nodes = set(ptree.keys())
        for children in ptree.values():
            ptree_nodes.update(children)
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

        graphs[name] = {
            "real_nodes": real_nodes_for_expert,
            "all_nodes": all_nodes_for_expert,
            "field_to_node_idx": field_to_node_idx,
            "edge_index": edge_index,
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
    ).to(device)
    obj = torch.load(ckpt_path, map_location=device)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def set_requires_grad(module: Optional[nn.Module], requires_grad: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = requires_grad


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
    if zero_rows.any():
        out[zero_rows] = 0.0
    return out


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
) -> Dict[str, Any]:
    params = list(model.parameters())
    if projector is not None:
        params += list(projector.parameters())
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    best_state = None
    best_projector_state = None
    best_val_f1 = -1.0
    best_epoch: Optional[int] = None
    history: List[Dict[str, float]] = []

    for epoch in range(int(max(0, epochs))):
        set_loader_epoch(train_loader, epoch)
        model.train()
        running_inst = 0.0
        running_layer = 0.0
        running_total = 0.0
        running_emb = 0.0
        steps = 0

        for batch in tqdm(train_loader, desc=f"[{exp_tag}] SSL-A epoch {epoch+1}/{epochs}", leave=True):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
            batch_core = {k: v for k, v in batch.items() if k != "__indices__"}
            flow_ids = batch_core.get("flow_ids", None)
            if flow_ids is None:
                raise RuntimeError("flow_ids missing in batch")
            unique_flow_ids, inverse_flow_index = torch.unique(flow_ids, sorted=False, return_inverse=True)
            num_flows = int(unique_flow_ids.numel())
            if num_flows <= 1:
                continue

            view1, _ = apply_node_feature_mask(batch_core, mask_ratio=mask_ratio, sink_name="__VIRTUAL_SINK__")
            view2, _ = apply_node_feature_mask(batch_core, mask_ratio=mask_ratio, sink_name="__VIRTUAL_SINK__")
            if enable_sink_edge_drop:
                view1 = apply_sink_edge_dropout(view1, sink_meta=sink_meta, p_drop=sink_drop_prob)
                view2 = apply_sink_edge_dropout(view2, sink_meta=sink_meta, p_drop=sink_drop_prob)

            _, _, z1_pkt, exp1 = model(view1, return_packet_repr=True, return_expert_embeddings=True)
            _, _, z2_pkt, exp2 = model(view2, return_packet_repr=True, return_expert_embeddings=True)
            loss_emb = torch.zeros((), device=z1_pkt.device, dtype=z1_pkt.dtype)
            if teacher_model is not None and lambda_emb > 0.0:
                teacher_in = None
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

            z1_flow = aggregate_packet_repr_by_flow(z1_pkt, inverse_flow_index, num_flows, pool_mode=flow_pool_mode)
            z2_flow = aggregate_packet_repr_by_flow(z2_pkt, inverse_flow_index, num_flows, pool_mode=flow_pool_mode)

            loss_inst = nt_xent_loss(z1_flow, z2_flow, temperature=temperature)
            loss_layer = (
                layer_consistency_loss(exp1, exp2, pair=("tcp_core", "tls_record"), temperature=temperature)
                if enable_layer_consistency
                else torch.zeros_like(loss_inst)
            )
            loss = lambda_inst * loss_inst + lambda_layer * loss_layer + float(lambda_emb) * loss_emb

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_inst += float(loss_inst.item())
            running_layer += float(loss_layer.item())
            running_total += float(loss.item())
            running_emb += float(loss_emb.item())
            steps += 1

        rec: Dict[str, float] = {
            "epoch": float(epoch + 1),
            "ssl_loss": running_total / max(1, steps),
            "inst_loss": running_inst / max(1, steps),
            "layer_loss": running_layer / max(1, steps),
            "emb_loss": running_emb / max(1, steps),
        }
        should_eval = (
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
                        checkpoint_metadata=checkpoint_metadata,
                        epoch=best_epoch,
                        best_val_f1_macro=best_val_f1,
                        checkpoint_kind="best",
                    )
                    torch.save(payload, best_ckpt_path)
        history.append(rec)

    if last_ckpt_path is not None:
        payload = build_checkpoint_payload(
            model=model,
            projector=projector,
            checkpoint_metadata=checkpoint_metadata,
            epoch=int(max(0, epochs)),
            best_val_f1_macro=float(best_val_f1) if best_val_f1 >= 0 else None,
            checkpoint_kind="last",
        )
        torch.save(payload, last_ckpt_path)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if projector is not None and best_projector_state is not None:
            projector.load_state_dict(best_projector_state, strict=True)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_val_f1) if best_val_f1 >= 0 else None,
    }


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
    eval_every_n_epochs: int = 1,
    teacher_model: Optional[HierarchicalMoE] = None,
    projector: Optional[ExpertProjectorMLP] = None,
    lambda_emb: float = 0.0,
    best_ckpt_path: Optional[Path] = None,
    last_ckpt_path: Optional[Path] = None,
    teacher_collate_fn: Optional[Any] = None,
    drop_field_names: Optional[List[str]] = None,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    params = list(model.parameters())
    if projector is not None:
        params += list(projector.parameters())
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    best_val_f1 = -1.0
    best_epoch: Optional[int] = None
    best_state = None
    best_projector_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(int(max(0, epochs))):
        set_loader_epoch(train_loader, epoch)
        model.train()
        total_loss = 0.0
        total_emb = 0.0
        total_items = 0

        for batch in tqdm(
            train_loader,
            desc=f"[{exp_tag}] Train epoch {epoch+1}/{epochs}",
            leave=True,
        ):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_field_names)
            any_key = get_primary_expert_key(batch)
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids", None)
            if flow_ids is None:
                raise RuntimeError("flow_ids missing in batch")

            logits, _, student_exp = model(batch, return_expert_embeddings=True)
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
            loss_emb = torch.zeros((), device=loss.device, dtype=loss.dtype)
            if teacher_model is not None and lambda_emb > 0.0:
                teacher_in = None
                if teacher_collate_fn is not None and "__indices__" in batch:
                    idx_tensor = batch["__indices__"]
                    idx_list = [int(x) for x in idx_tensor.detach().cpu().tolist()]
                    teacher_in = teacher_collate_fn(idx_list)
                    teacher_in = move_batch_to_device(teacher_in, device)
                else:
                    teacher_in = batch
                teacher_in = maybe_drop_fields_from_batch(teacher_in, drop_field_names=drop_field_names)
                with torch.no_grad():
                    _, _, teacher_exp = teacher_model(teacher_in, return_expert_embeddings=True)
                loss_emb = embedding_distill_loss_mse(student_exp, teacher_exp, projector=projector)
                loss = loss + float(lambda_emb) * loss_emb
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item()) * int(flow_labels.size(0))
            total_emb += float(loss_emb.item()) * int(flow_labels.size(0))
            total_items += int(flow_labels.size(0))

        rec: Dict[str, float] = {
            "epoch": float(epoch + 1),
            "train_loss": total_loss / max(1, total_items),
            "emb_loss": total_emb / max(1, total_items),
        }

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
                if projector is not None:
                    best_projector_state = {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()}
                if best_ckpt_path is not None:
                    payload = build_checkpoint_payload(
                        model=model,
                        projector=projector,
                        checkpoint_metadata=checkpoint_metadata,
                        epoch=best_epoch,
                        best_val_f1_macro=best_val_f1,
                        checkpoint_kind="best",
                    )
                    torch.save(payload, best_ckpt_path)

        history.append(rec)

    if last_ckpt_path is not None:
        payload = build_checkpoint_payload(
            model=model,
            projector=projector,
            checkpoint_metadata=checkpoint_metadata,
            epoch=int(max(0, epochs)),
            best_val_f1_macro=float(best_val_f1) if best_val_f1 >= 0 else None,
            checkpoint_kind="last",
        )
        torch.save(payload, last_ckpt_path)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if projector is not None and best_projector_state is not None:
            projector.load_state_dict(best_projector_state, strict=True)

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_val_f1) if best_val_f1 >= 0 else None,
    }


@dataclass
class RunConfig:
    dataset_name: str = "cstnet_tls_1.3"
    root_path: str = "./data"
    config_path: str = "./configs/fields_embedding.yaml"
    batch_size: int = 1024
    num_workers: int = 2
    persistent_workers: bool = True
    prefetch_factor: int = 2
    teacher_hidden_dim: int = 128
    student_hidden_dim: int = 32
    student_init_mode: str = "random"
    init_student_metadata_path: Optional[str] = None
    num_heads: int = 4
    dropout_rate: float = 0.1
    stage_a_epochs: int = 100
    stage_b_epochs: int = 100
    eval_every_n_epochs: int = 5
    stage_a_lr: float = 1e-3
    stage_a2_lr_factor: float = 0.05
    stage_a_weight_decay: float = 1e-4
    stage_b_lr: float = 5e-4
    stage_b_weight_decay: float = 1e-4
    temperature: float = 0.2
    lambda_inst: float = 1.0
    lambda_layer: float = 0.2
    enable_layer_consistency: bool = True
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
    drop_last_train_flow_batch: bool = False
    enabled_layers: Tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    enable_virtual_sink: bool = True
    virtual_sink_name: str = "__VIRTUAL_SINK__"
    drop_field_names: Tuple[str, ...] = ("tls.handshake.extensions_server_name",)
    seed: int = 42


USER_SETTINGS: Dict[str, Any] = {
    # ==============================
    # Edit Here Before Running
    # ==============================
    "dataset_name": "cstnet_tls_1.3",
    "root_path": "./data",
    "config_path": "./configs/fields_embedding.yaml",
    # If None, script will use the default naming rule:
    # ./outputs/distilled_ptg/{dataset_name}/{dataset_name}_ptgd.json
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
    "stage_a_lr": 1e-3,
    "stage_a2_lr_factor": 0.05,
    "stage_a_weight_decay": 1e-4,
    "stage_b_lr": 5e-4,
    "stage_b_weight_decay": 1e-4,
    "temperature": 0.2,
    "lambda_inst": 1.0,
    "lambda_layer": 0.2,
    "enable_layer_consistency": True,
    "mask_ratio": 0.3,
    "enable_sink_edge_drop": True,
    "sink_drop_prob": 0.10,
    "flow_pool_mode": "max",
    "enable_flow_centric_batching": True,
    "flow_micro_packets_per_flow": 32,
    "flow_macro_flows_per_batch": 32,
    "drop_last_train_flow_batch": False,
    "teacher_hidden_dim": 128,
    "student_hidden_dim": 32,
    "student_init_mode": "random",
    "init_student_metadata_path": None,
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
    "drop_field_names": ["tls.handshake.extensions_server_name"],
    "seed": 42,
    # Output root; final run dir = {output_root}/{dataset_name}/distill_comparison/{timestamp}
    "output_root": "./outputs",
}


def make_run_config_from_user_settings(settings: Dict[str, Any]) -> RunConfig:
    cfg = RunConfig()
    for k, v in settings.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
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
    vocab_path = Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml"

    train_df_raw = pd.read_csv(train_csv_path, dtype=str)
    val_df_raw = pd.read_csv(val_csv_path, dtype=str) if val_csv_path.exists() else pd.DataFrame()
    test_df_raw = pd.read_csv(test_csv_path, dtype=str) if test_csv_path.exists() else pd.DataFrame()
    dataset_fingerprint = {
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
    code_fingerprint = build_code_fingerprint(device)
    experiment_metadata = {
        "experiment_name": str(name),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "distilled_graph_spec_path": distilled_graph_spec_path,
        "distilled_graph_spec_fingerprint": file_fingerprint(
            Path(distilled_graph_spec_path) if distilled_graph_spec_path else None
        ),
        "field_config_fingerprint": file_fingerprint(Path(cfg.config_path)),
        "dataset_fingerprint": dataset_fingerprint,
        "schema_drop_meta": schema_drop_meta,
        "code_fingerprint": code_fingerprint,
    }

    label_to_id = build_label_mapping(train_df_effective, val_df_effective, test_df_effective)
    train_df = ensure_label_columns(train_df_effective, label_to_id)
    val_df = ensure_label_columns(val_df_effective, label_to_id) if len(val_df_effective) else pd.DataFrame()
    test_df = ensure_label_columns(test_df_effective, label_to_id) if len(test_df_effective) else pd.DataFrame()

    train_dataset = GNNTrafficDataset(
        train_df,
        config_path=cfg.config_path,
        vocab_path=str(vocab_path),
        enabled_layers=list(cfg.enabled_layers),
        use_flow_features=False,
        use_ip_address=cfg.use_ip_address,
        use_mac_address=cfg.use_mac_address,
        use_port=cfg.use_port,
        backbone_mode="expert_local",
        enable_virtual_sink=cfg.enable_virtual_sink,
        virtual_sink_name=cfg.virtual_sink_name,
        obfuscation_config=None,
        distilled_graph_spec_path=distilled_graph_spec_path,
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(cfg.seed)
    train_collate = CollateWithIndices(train_dataset)
    common_loader_kwargs = {
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "collate_fn": train_collate,
        "persistent_workers": (cfg.persistent_workers and cfg.num_workers > 0),
        "generator": loader_generator,
    }
    if cfg.num_workers > 0:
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
    if len(val_df) > 0:
        val_dataset = GNNTrafficDataset(
            val_df,
            config_path=cfg.config_path,
            vocab_path=str(vocab_path),
            enabled_layers=list(cfg.enabled_layers),
            use_flow_features=False,
            use_ip_address=cfg.use_ip_address,
            use_mac_address=cfg.use_mac_address,
            use_port=cfg.use_port,
            backbone_mode="expert_local",
            enable_virtual_sink=cfg.enable_virtual_sink,
            virtual_sink_name=cfg.virtual_sink_name,
            obfuscation_config=None,
            distilled_graph_spec_path=distilled_graph_spec_path,
        )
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
    if len(test_df) > 0:
        test_dataset = GNNTrafficDataset(
            test_df,
            config_path=cfg.config_path,
            vocab_path=str(vocab_path),
            enabled_layers=list(cfg.enabled_layers),
            use_flow_features=False,
            use_ip_address=cfg.use_ip_address,
            use_mac_address=cfg.use_mac_address,
            use_port=cfg.use_port,
            backbone_mode="expert_local",
            enable_virtual_sink=cfg.enable_virtual_sink,
            virtual_sink_name=cfg.virtual_sink_name,
            obfuscation_config=None,
            distilled_graph_spec_path=distilled_graph_spec_path,
        )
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

    num_classes = int(max(2, len(label_to_id)))
    is_distilled_run = distilled_graph_spec_path is not None
    model_hidden_dim = cfg.student_hidden_dim if is_distilled_run else cfg.teacher_hidden_dim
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
    if is_distilled_run and cfg.enable_embedding_distill and teacher_stage_a_ckpt is not None and teacher_stage_a_ckpt.exists():
        teacher_train_dataset = GNNTrafficDataset(
            train_df,
            config_path=cfg.config_path,
            vocab_path=str(vocab_path),
            enabled_layers=list(cfg.enabled_layers),
            use_flow_features=False,
            use_ip_address=cfg.use_ip_address,
            use_mac_address=cfg.use_mac_address,
            use_port=cfg.use_port,
            backbone_mode="expert_local",
            enable_virtual_sink=cfg.enable_virtual_sink,
            virtual_sink_name=cfg.virtual_sink_name,
            obfuscation_config=None,
            distilled_graph_spec_path=None,
        )
        teacher_train_collate_fn = teacher_train_dataset.collate_from_index
        full_graphs = build_full_expert_graphs_for_flops(train_dataset)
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
        ).to(device)
        obj_a = torch.load(teacher_stage_a_ckpt, map_location=device)
        teacher_model_a.load_state_dict(obj_a.get("model_state_dict", obj_a), strict=True)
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
            ).to(device)
            obj_b = torch.load(teacher_stage_b_ckpt, map_location=device)
            teacher_model_b.load_state_dict(obj_b.get("model_state_dict", obj_b), strict=True)
            teacher_model_b.eval()
            for p in teacher_model_b.parameters():
                p.requires_grad = False

        teacher_experts = sorted(list(model.gnn_expert_names))
        projector = ExpertProjectorMLP(
            expert_names=teacher_experts,
            student_dim=cfg.student_hidden_dim,
            teacher_dim=cfg.teacher_hidden_dim,
        ).to(device)

    sink_meta = build_sink_metadata(train_dataset.expert_graphs, sink_name=cfg.virtual_sink_name)
    stage_a_best_ckpt = exp_dir / "best_stage_a_val_f1.pth"
    stage_a_last_ckpt = exp_dir / "last_stage_a.pth"
    if is_distilled_run and cfg.enable_embedding_distill and cfg.enable_three_phase_warmup and projector is not None and teacher_model_a is not None:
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
        )
        stage_a_info = {
            "mode": "three_phase",
            "phase_a1_self": a1,
            "phase_a2_projection": a2,
            "phase_a3_joint": a3,
            "best_epoch": a3.get("best_epoch", None),
            "best_val_f1_macro": a3.get("best_val_f1_macro", None),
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
        )

    stage_b_best_ckpt = exp_dir / "best_stage_b_val_f1.pth"
    stage_b_last_ckpt = exp_dir / "last_stage_b.pth"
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
        eval_every_n_epochs=cfg.eval_every_n_epochs,
        teacher_model=teacher_model_b,
        projector=projector,
        lambda_emb=(cfg.lambda_emb_stage_b if (is_distilled_run and cfg.enable_embedding_distill) else 0.0),
        best_ckpt_path=stage_b_best_ckpt,
        last_ckpt_path=stage_b_last_ckpt,
        teacher_collate_fn=teacher_train_collate_fn,
        drop_field_names=list(cfg.drop_field_names),
        checkpoint_metadata={**experiment_metadata, "training_stage": "stage_b"},
    )

    test_metrics = None
    test_cm_path = None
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

    result = {
        "experiment_name": name,
        "created_at": experiment_metadata["created_at"],
        "config": experiment_metadata["config"],
        "dataset_fingerprint": dataset_fingerprint,
        "schema_drop_meta": schema_drop_meta,
        "code_fingerprint": code_fingerprint,
        "field_config_fingerprint": experiment_metadata["field_config_fingerprint"],
        "distilled_graph_spec_fingerprint": experiment_metadata["distilled_graph_spec_fingerprint"],
        "distilled_graph_spec_path": distilled_graph_spec_path,
        "hidden_dim_used": int(model_hidden_dim),
        "num_classes": num_classes,
        "steps_per_epoch": int(len(train_loader)),
        "params": params,
        "params_projector": count_parameters(projector) if projector is not None else None,
        "flops_current": flops_current,
        "flops_baseline_full": flops_full,
        "stage_a_info": stage_a_info,
        "stage_b_info": stage_b_info,
        "test_metrics": test_metrics,
        "test_confusion_matrix_csv": str(test_cm_path) if test_cm_path is not None else None,
        "checkpoints": {
            "best_stage_a_val_f1": str(stage_a_best_ckpt),
            "last_stage_a": str(stage_a_last_ckpt),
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
                cols = [c for c in ["expert_name", "feature_name", "importance_score"] if c in tmp.columns]
                if set(cols) == {"expert_name", "feature_name", "importance_score"}:
                    rows.append(tmp[["expert_name", "feature_name", "importance_score"]])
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
