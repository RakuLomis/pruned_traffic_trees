from __future__ import annotations

from typing import Any, Dict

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

    base_edge_index = base_edge_index_from_fixed_batch(data, n)
    edge_index = repeat_edge_index_for_graphs(base_edge_index, n, sub_batch_size)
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
