from __future__ import annotations

from typing import Dict, Any, Tuple
import copy
import torch


_PYG_META_KEYS = {"edge_index", "batch", "ptr", "y", "num_nodes"}


def _iter_pyg_data_items(data):
    """Yield (name, value) pairs across PyG versions."""
    if hasattr(data, "keys"):
        keys = data.keys() if callable(data.keys) else data.keys
        for attr in list(keys):
            yield attr, getattr(data, attr)
        return
    for item in data:
        if isinstance(item, tuple) and len(item) == 2:
            yield item


def clone_batch_dict(batch_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a safe clone for augmentation without mutating the source batch.
    """
    out: Dict[str, Any] = {}
    for k, v in batch_dict.items():
        if torch.is_tensor(v):
            out[k] = v.clone()
            continue
        if hasattr(v, "clone"):
            try:
                out[k] = v.clone()
                continue
            except Exception:
                pass
        if hasattr(v, "to_dict"):  # likely a PyG Data object
            new_v = copy.copy(v)
            for attr, val in _iter_pyg_data_items(v):
                if torch.is_tensor(val):
                    setattr(new_v, attr, val.clone())
            out[k] = new_v
            continue
        out[k] = copy.deepcopy(v)
    return out


def _is_physical_node_attr(attr_name: str, sink_name: str) -> bool:
    if attr_name in _PYG_META_KEYS:
        return False
    if attr_name == sink_name:
        return False
    # Heuristic: physical protocol fields are dot-notated.
    return "." in attr_name


def _copy_view_containers(value: Any) -> Any:
    """Internal read-only-storage view; copy containers, replace writable tensors.

    Unlike clone_batch_dict this deliberately shares tensor storage. Callers must
    never mutate shared inputs in-place. PyG's copy creates an independent store
    while preserving attribute iteration order (and hence augmentation RNG order).
    """
    if torch.is_tensor(value):
        return value
    if hasattr(value, "to_dict") and hasattr(value, "edge_index"):
        result = copy.copy(value)
        for name, item in _iter_pyg_data_items(value):
            if not torch.is_tensor(item):
                setattr(result, name, _copy_view_containers(item))
        return result
    if isinstance(value, dict):
        return {key: _copy_view_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_view_containers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_view_containers(item) for item in value)
    return copy.deepcopy(value)


def _copy_for_augmentation(batch_dict: Dict[str, Any], copy_mode: str) -> Dict[str, Any]:
    if copy_mode == "full":
        return clone_batch_dict(batch_dict)
    if copy_mode == "selective":
        return _copy_view_containers(batch_dict)
    raise ValueError("augmentation copy_mode must be full or selective")


def apply_node_feature_mask(
    batch_dict: Dict[str, Any],
    mask_ratio: float = 0.15,
    sink_name: str = "__VIRTUAL_SINK__",
    mask_semantics: str = "zero_legacy",
    *,
    copy_mode: str = "full",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Randomly mask physical node features in each expert batch.
    Returns augmented batch and a simple mask-info dict.
    """
    mask_ratio = float(max(0.0, min(1.0, mask_ratio)))
    mask_semantics = str(mask_semantics).strip().lower()
    if mask_semantics not in {"zero_legacy", "explicit_token"}:
        raise ValueError(f"unsupported SSL mask semantics: {mask_semantics!r}")
    aug = _copy_for_augmentation(batch_dict, copy_mode)
    mask_info: Dict[str, Any] = {}

    for expert_name, data in aug.items():
        if expert_name in {
            "flow_ids",
            "packet_positions",
            "packet_dir",
            "informative_mask",
            "flow_stats",
            "expert_presence_mask",
            "expert_presence_names",
            "__indices__",
        }:
            continue
        if not hasattr(data, "edge_index"):
            continue
        expert_masked = []
        explicit_names = []
        explicit_masks = []
        for attr_name, val in list(_iter_pyg_data_items(data)):
            if not torch.is_tensor(val):
                continue
            if not _is_physical_node_attr(attr_name, sink_name):
                continue

            # Preserve the dense path's RNG stream when an expert was compacted
            # in the DataLoader. Inactive rows are sampled and discarded so a
            # fixed seed produces the same masks for later experts/fields.
            original_indices = getattr(data, "original_graph_indices", None)
            original_count = getattr(data, "original_graph_count", None)
            is_presence_pair = val.ndim == 2 and int(val.size(1)) == 2 and val.dtype.is_floating_point
            if original_indices is not None and original_count is not None:
                dense_shape = (int(original_count),) if is_presence_pair else (int(original_count), *tuple(val.shape[1:]))
                dense_keep = torch.rand(
                    dense_shape,
                    device=val.device,
                    dtype=torch.float32,
                ) > mask_ratio
                keep = dense_keep.index_select(
                    0,
                    original_indices.to(device=val.device, dtype=torch.long),
                )
            elif is_presence_pair:
                keep = torch.rand((int(val.size(0)),), device=val.device, dtype=torch.float32) > mask_ratio
            else:
                keep = torch.rand_like(val.float()) > mask_ratio
            masked_positions = ~keep
            if masked_positions.dim() > 1:
                packet_mask = masked_positions.reshape(masked_positions.size(0), -1).any(dim=1)
            else:
                packet_mask = masked_positions
            keep_for_val = keep.unsqueeze(1) if (is_presence_pair and keep.ndim == 1) else keep
            if mask_semantics == "explicit_token":
                explicit_names.append(str(attr_name))
                explicit_masks.append(packet_mask.to(dtype=torch.bool))
            elif val.dtype.is_floating_point:
                setattr(data, attr_name, val * keep_for_val.to(val.dtype))
            else:
                setattr(data, attr_name, torch.where(keep_for_val, val, torch.zeros_like(val)))
            expert_masked.append(attr_name)
        if mask_semantics == "explicit_token":
            if explicit_masks:
                data.ssl_field_mask = torch.stack(explicit_masks, dim=1).contiguous()
            else:
                batch_size = int(data.y.size(0)) if hasattr(data, "y") else 0
                data.ssl_field_mask = torch.empty(
                    (batch_size, 0), dtype=torch.bool, device=data.edge_index.device
                )
            data.ssl_field_mask_names = explicit_names
        mask_info[expert_name] = expert_masked

    return aug, mask_info


def build_sink_metadata(
    expert_graph_info: Dict[str, Dict[str, Any]],
    sink_name: str = "__VIRTUAL_SINK__",
) -> Dict[str, Dict[str, int]]:
    """
    Build per-expert sink metadata from dataset graph info.
    """
    meta: Dict[str, Dict[str, int]] = {}
    for expert_name, info in expert_graph_info.items():
        all_nodes = info.get("all_nodes", [])
        if sink_name in all_nodes:
            sink_idx = int(all_nodes.index(sink_name))
            edge_index = info.get("edge_index")
            sink_edges_per_graph = 0
            if torch.is_tensor(edge_index) and edge_index.numel() > 0:
                sink_edges_per_graph = int(
                    (
                        (edge_index[0] == sink_idx)
                        | (edge_index[1] == sink_idx)
                    ).sum().item()
                )
            meta[expert_name] = {
                "sink_idx": sink_idx,
                "num_nodes_per_graph": int(len(all_nodes)),
                "sink_edges_per_graph": sink_edges_per_graph,
            }
    return meta


def apply_sink_edge_dropout(
    batch_dict: Dict[str, Any],
    sink_meta: Dict[str, Dict[str, int]],
    p_drop: float = 0.10,
    *,
    copy_mode: str = "full",
) -> Dict[str, Any]:
    """
    Randomly drop only sink-related edges in batched graphs.
    """
    p_drop = float(max(0.0, min(1.0, p_drop)))
    if p_drop <= 0.0:
        return _copy_for_augmentation(batch_dict, copy_mode)

    aug = _copy_for_augmentation(batch_dict, copy_mode)
    for expert_name, cfg in sink_meta.items():
        if expert_name not in aug:
            continue
        data = aug[expert_name]
        if not hasattr(data, "edge_index"):
            continue
        edge_index = data.edge_index
        if not torch.is_tensor(edge_index) or edge_index.numel() == 0:
            continue

        n = int(cfg["num_nodes_per_graph"])
        sink_idx = int(cfg["sink_idx"])
        src_local = edge_index[0] % n
        dst_local = edge_index[1] % n
        sink_edge = (src_local == sink_idx) | (dst_local == sink_idx)

        batch_size = int(data.num_nodes) // max(1, n)
        sink_edge_count = int(cfg.get("sink_edges_per_graph", 0)) * batch_size
        if sink_edge_count <= 0:
            continue
        original_indices = getattr(data, "original_graph_indices", None)
        original_count = getattr(data, "original_graph_count", None)
        sink_edges_per_graph = int(cfg.get("sink_edges_per_graph", 0))
        if original_indices is not None and original_count is not None:
            dense_random = torch.rand(
                (int(original_count), sink_edges_per_graph),
                device=edge_index.device,
            )
            sink_random = dense_random.index_select(
                0,
                original_indices.to(device=edge_index.device, dtype=torch.long),
            ).reshape(-1)
        else:
            sink_random = torch.rand(sink_edge_count, device=edge_index.device)
        keep = torch.ones(edge_index.size(1), dtype=torch.bool, device=edge_index.device)
        keep[sink_edge] = sink_random > p_drop
        data.edge_index = edge_index[:, keep]

    return aug
