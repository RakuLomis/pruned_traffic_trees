from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch
from torch_geometric.data import Data


def iter_pyg_data_items(data: Data):
    """Yield (name, value) pairs across PyG versions."""
    if hasattr(data, "keys"):
        keys = data.keys() if callable(data.keys) else data.keys
        for key in list(keys):
            yield key, getattr(data, key)
        return
    for item in data:
        if isinstance(item, tuple) and len(item) == 2:
            yield item


def repeat_edge_index_for_graphs(
    base_edge_index: torch.Tensor,
    num_nodes_per_graph: int,
    batch_size: int,
) -> torch.Tensor:
    if base_edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=base_edge_index.device)
    offsets = (
        torch.arange(batch_size, dtype=base_edge_index.dtype, device=base_edge_index.device)
        .view(batch_size, 1, 1)
        * int(num_nodes_per_graph)
    )
    repeated = base_edge_index.unsqueeze(0) + offsets
    return repeated.permute(1, 0, 2).reshape(2, -1).contiguous()


def base_edge_index_from_fixed_batch(data: Data, num_nodes_per_graph: int) -> torch.Tensor:
    n = int(num_nodes_per_graph)
    if data.edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=data.edge_index.device)
    src = data.edge_index[0]
    dst = data.edge_index[1]
    keep = (src < n) & (dst < n)
    return data.edge_index[:, keep].contiguous()


def select_fixed_size_graphs(data: Data, graph_indices: torch.Tensor, num_nodes_per_graph: int) -> Data:
    """Select graphs from a fixed-size PyG batch and rebuild edge_index/batch.

    The project dataset batches each expert as B copies of the same protocol
    graph, so every graph has the same number of nodes and field tensors are
    stored at graph level with shape [B, ...].
    """
    if graph_indices.ndim != 1:
        graph_indices = graph_indices.view(-1)
    graph_indices = graph_indices.to(device=data.edge_index.device, dtype=torch.long)
    sub_batch_size = int(graph_indices.numel())
    n = int(num_nodes_per_graph)

    original_graphs = int(data.num_nodes) // max(1, n)
    graph_mapping = torch.full(
        (original_graphs,),
        -1,
        dtype=torch.long,
        device=data.edge_index.device,
    )
    graph_mapping.index_copy_(
        0,
        graph_indices,
        torch.arange(sub_batch_size, dtype=torch.long, device=data.edge_index.device),
    )
    source_graph = torch.div(data.edge_index[0], n, rounding_mode="floor")
    target_graph = torch.div(data.edge_index[1], n, rounding_mode="floor")
    keep_edges = (source_graph == target_graph) & (graph_mapping[source_graph] >= 0)
    selected_edges = data.edge_index[:, keep_edges]
    selected_graphs = source_graph[keep_edges]
    edge_index = (
        selected_edges.remainder(n)
        + graph_mapping[selected_graphs].unsqueeze(0) * n
    ).contiguous()
    batch_vec = torch.arange(sub_batch_size, dtype=torch.long, device=data.edge_index.device).repeat_interleave(n)

    out: Dict[str, Any] = {
        "edge_index": edge_index,
        "batch": batch_vec,
        "num_nodes": sub_batch_size * n,
    }
    if hasattr(data, "y") and torch.is_tensor(data.y):
        original_batch_size = int(data.y.size(0))
    elif hasattr(data, "num_nodes"):
        original_batch_size = int(data.num_nodes) // max(1, n)
    else:
        original_batch_size = 0

    for key, value in iter_pyg_data_items(data):
        if key in {"edge_index", "batch", "ptr", "num_nodes"}:
            continue
        if torch.is_tensor(value) and value.ndim >= 1 and int(value.size(0)) == original_batch_size:
            try:
                out[key] = value.index_select(0, graph_indices.to(value.device))
                continue
            except RuntimeError:
                pass
        out[key] = value

    if hasattr(data, "y") and torch.is_tensor(data.y):
        out["y"] = data.y.index_select(0, graph_indices.to(data.y.device))

    return Data(**out)


def concat_fixed_size_graph_batches(
    left: Data,
    right: Data,
    num_nodes_per_graph: int,
) -> Data:
    """Concatenate two aligned fixed-topology graph batches without CPU copies."""
    n = int(num_nodes_per_graph)
    left_graphs = int(left.num_nodes) // max(1, n)
    right_graphs = int(right.num_nodes) // max(1, n)
    if left_graphs != right_graphs:
        raise ValueError("SSL views must contain the same number of packet graphs")
    left_original_indices = getattr(left, "original_graph_indices", None)
    right_original_indices = getattr(right, "original_graph_indices", None)
    left_original_count = getattr(left, "original_graph_count", None)
    right_original_count = getattr(right, "original_graph_count", None)
    compact = left_original_indices is not None or right_original_indices is not None
    if compact:
        if left_original_indices is None or right_original_indices is None:
            raise ValueError("compact SSL metadata is present in only one view")
        if left_original_count is None or right_original_count is None:
            raise ValueError("compact SSL view is missing original_graph_count")
        if int(left_original_count) != int(right_original_count):
            raise ValueError("compact SSL views have different logical packet counts")
        left_idx = left_original_indices.to(
            device=left.edge_index.device, dtype=torch.long
        ).view(-1)
        right_idx = right_original_indices.to(
            device=left.edge_index.device, dtype=torch.long
        ).view(-1)
        if int(left_idx.numel()) != left_graphs or int(right_idx.numel()) != right_graphs:
            raise ValueError("compact SSL indices do not match physical graph counts")
        if not torch.equal(left_idx, right_idx):
            raise ValueError("compact SSL views must have identical active packet indices")

    out: Dict[str, Any] = {}
    keys = {key for key, _ in iter_pyg_data_items(left)} | {
        key for key, _ in iter_pyg_data_items(right)
    }
    for key in keys:
        if key in {"edge_index", "batch", "ptr", "num_nodes"}:
            continue
        left_value = getattr(left, key, None)
        right_value = getattr(right, key, None)
        if torch.is_tensor(left_value) and torch.is_tensor(right_value):
            if left_value.ndim >= 1 and int(left_value.size(0)) == left_graphs:
                out[key] = torch.cat([left_value, right_value], dim=0).contiguous()
            elif torch.equal(left_value, right_value):
                out[key] = left_value
            else:
                raise ValueError(f"cannot concatenate graph attribute {key!r}")
        elif left_value == right_value:
            out[key] = left_value
        else:
            raise ValueError(f"SSL graph metadata differs for {key!r}")

    left_edges = left.edge_index
    right_edges = right.edge_index + int(left.num_nodes)
    out["edge_index"] = torch.cat([left_edges, right_edges], dim=1).contiguous()
    out["batch"] = torch.arange(
        left_graphs + right_graphs,
        dtype=torch.long,
        device=left.edge_index.device,
    ).repeat_interleave(n)
    out["num_nodes"] = int(left.num_nodes) + int(right.num_nodes)
    if compact:
        logical_count = int(left_original_count)
        out["original_graph_indices"] = torch.cat(
            [left_idx, right_idx + logical_count], dim=0
        ).contiguous()
        out["original_graph_count"] = 2 * logical_count
    return Data(**out)


def concat_ssl_views(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    sink_meta: Mapping[str, Mapping[str, int]],
) -> Tuple[Dict[str, Any], int]:
    """Pack two independently augmented SSL views into one model forward."""
    if set(left) != set(right):
        raise ValueError("SSL view keys differ")
    packet_count = None
    for logical_key in ("flow_ids", "packet_positions", "expert_presence_mask"):
        logical_value = left.get(logical_key)
        right_logical_value = right.get(logical_key)
        if torch.is_tensor(logical_value) and torch.is_tensor(right_logical_value):
            if logical_value.ndim < 1 or right_logical_value.ndim < 1:
                continue
            if int(logical_value.size(0)) != int(right_logical_value.size(0)):
                raise ValueError("SSL views have different logical packet counts")
            packet_count = int(logical_value.size(0))
            break
    if packet_count is None:
        raise ValueError("cannot infer logical packet count for SSL view concat")
    out: Dict[str, Any] = {}
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if key in sink_meta and hasattr(left_value, "edge_index"):
            out[key] = concat_fixed_size_graph_batches(
                left_value,
                right_value,
                int(sink_meta[key]["num_nodes_per_graph"]),
            )
            original_count = getattr(left_value, "original_graph_count", None)
            current_count = (
                int(original_count)
                if original_count is not None
                else int(left_value.num_nodes)
                // max(1, int(sink_meta[key]["num_nodes_per_graph"]))
            )
            if current_count != packet_count:
                raise ValueError(
                    f"expert {key!r} logical packet count differs from SSL view"
                )
        elif torch.is_tensor(left_value) and torch.is_tensor(right_value):
            out[key] = torch.cat([left_value, right_value], dim=0).contiguous()
        elif key == "expert_presence_names" and left_value == right_value:
            out[key] = left_value
        elif left_value == right_value:
            out[key] = left_value
        else:
            raise ValueError(f"cannot concatenate SSL view key {key!r}")
    return out, packet_count
