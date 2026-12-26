from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from models.ProtocolTreeGAttention_le import HierarchicalMoE
from utils.pyg_batch_utils import select_fixed_size_graphs


class SparseHierarchicalMoE(HierarchicalMoE):
    """
    Presence-aware sparse variant of the dense PTT HierarchicalMoE.

    PTT-Sparse-v0 keeps the original post-expert gating head for checkpoint
    compatibility, but skips an expert for a whole batch when no sample in the
    batch contains fields routed to that expert. Per-sample inactive experts are
    masked out before aggregation.
    """

    def __init__(
        self,
        *args,
        sparse_mask_mode: str = "presence_mask",
        sparse_dispatch_mode: str = "batch",
        renormalize_sparse_weights: bool = False,
        always_keep_experts: Optional[List[str]] = None,
        presence_mask_enabled: Optional[bool] = None,
        actual_skip_enabled: Optional[bool] = None,
        collect_runtime_stats: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sparse_mask_mode = str(sparse_mask_mode)
        if self.sparse_mask_mode not in {"presence_mask", "batch_skip_only", "none"}:
            raise ValueError(f"Unsupported sparse_mask_mode: {self.sparse_mask_mode}")
        self.sparse_dispatch_mode = str(sparse_dispatch_mode)
        if self.sparse_dispatch_mode not in {"batch", "grouped"}:
            raise ValueError(f"Unsupported sparse_dispatch_mode: {self.sparse_dispatch_mode}")
        self.renormalize_sparse_weights = bool(renormalize_sparse_weights)
        self.always_keep_experts = set(always_keep_experts or [])
        self._explicit_presence_controls = presence_mask_enabled is not None
        self.presence_mask_enabled = (
            self.sparse_mask_mode == "presence_mask"
            if presence_mask_enabled is None
            else bool(presence_mask_enabled)
        )
        self.actual_skip_enabled = True if actual_skip_enabled is None else bool(actual_skip_enabled)
        self.collect_runtime_stats = bool(collect_runtime_stats)
        self._latest_sparse_stats: Dict[str, Any] = {}

    def _infer_batch_size(self, batch_dict: Dict[str, Any], presence_mask: Optional[torch.Tensor]) -> int:
        if presence_mask is not None:
            return int(presence_mask.size(0))
        for name in self.gnn_expert_names:
            data = batch_dict.get(name)
            if data is None:
                continue
            if hasattr(data, "num_graphs"):
                return int(data.num_graphs)
            if hasattr(data, "y") and data.y is not None:
                return int(data.y.size(0))
            if hasattr(data, "batch") and data.batch is not None and data.batch.numel() > 0:
                return int(data.batch.max().item()) + 1
        if self.use_flow_features and "flow_stats" in batch_dict:
            return int(batch_dict["flow_stats"].size(0))
        raise ValueError("Cannot infer batch size for sparse MoE forward.")

    def _presence_mask_for_model(self, batch_dict: Dict[str, Any], device: torch.device) -> Optional[torch.Tensor]:
        mask = batch_dict.get("expert_presence_mask")
        if mask is None:
            return None
        mask = mask.to(device=device, dtype=torch.float32)
        names = batch_dict.get("expert_presence_names")
        if names is None:
            if mask.size(1) != len(self.gnn_expert_names):
                raise ValueError(
                    "expert_presence_mask width does not match model experts and "
                    "expert_presence_names is missing."
                )
            return mask

        name_to_idx = {str(name): i for i, name in enumerate(names)}
        columns = []
        for expert_name in self.gnn_expert_names:
            idx = name_to_idx.get(expert_name)
            if idx is None:
                columns.append(torch.zeros(mask.size(0), device=device, dtype=torch.float32))
            else:
                columns.append(mask[:, idx])
        return torch.stack(columns, dim=1).contiguous()

    def _zero_embedding(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, int(self.hidden_dim), device=device)

    def forward(
        self,
        batch_dict: Dict[str, Any],
        return_packet_repr: bool = False,
        return_expert_embeddings: bool = False,
        return_moe_details: bool = False,
    ):
        device = next(self.parameters()).device
        raw_presence = self._presence_mask_for_model(batch_dict, device)
        if raw_presence is None and self._explicit_presence_controls and self.presence_mask_enabled:
            raise ValueError("presence_mask_enabled=True requires expert_presence_mask")
        batch_size = self._infer_batch_size(batch_dict, raw_presence)
        presence_mask = raw_presence
        if presence_mask is None:
            presence_mask = torch.ones(
                batch_size,
                len(self.gnn_expert_names),
                device=device,
                dtype=torch.float32,
            )
        else:
            presence_mask = presence_mask.clone()

        if self.always_keep_experts:
            for idx, expert_name in enumerate(self.gnn_expert_names):
                if expert_name in self.always_keep_experts:
                    presence_mask[:, idx] = 1.0

        expert_embeddings: List[torch.Tensor] = []
        expert_embedding_dict: Dict[str, torch.Tensor] = {}
        all_gates: Dict[str, torch.Tensor] = {}
        executed_experts: List[str] = []
        skipped_experts: List[str] = []
        executed_mask_columns: List[torch.Tensor] = []
        active_sample_counts: Dict[str, int] = {}
        executed_sample_counts: Dict[str, int] = {}
        skipped_sample_counts: Dict[str, int] = {}

        for expert_idx, name in enumerate(self.gnn_expert_names):
            expert_data = batch_dict.get(name)
            compact_idx = getattr(expert_data, "original_graph_indices", None)
            if compact_idx is not None:
                active_idx = compact_idx.to(device=device, dtype=torch.long).view(-1)
            else:
                active_idx = torch.nonzero(
                    presence_mask[:, expert_idx] > 0.0,
                    as_tuple=False,
                ).view(-1)
            active_sample_counts[name] = int(active_idx.numel())
            if compact_idx is not None and not self.actual_skip_enabled:
                raise ValueError("compact grouped dispatch requires actual_skip_enabled=True")
            if compact_idx is not None:
                run_idx = active_idx
            elif not self.actual_skip_enabled:
                run_idx = torch.arange(batch_size, device=device)
            elif self.sparse_dispatch_mode == "grouped":
                run_idx = active_idx
            elif active_idx.numel() > 0:
                run_idx = torch.arange(batch_size, device=device)
            else:
                run_idx = active_idx

            if run_idx.numel() > 0 and name in batch_dict:
                if compact_idx is not None:
                    sub_data = expert_data
                    sub_embedding, gate = self.experts[name](sub_data)
                    embedding = self._zero_embedding(batch_size, device)
                    embedding.index_copy_(0, run_idx, sub_embedding)
                elif run_idx.numel() < batch_size:
                    num_nodes_per_graph = len(self.experts[name].node_fields)
                    sub_data = select_fixed_size_graphs(
                        batch_dict[name],
                        graph_indices=run_idx,
                        num_nodes_per_graph=num_nodes_per_graph,
                    )
                    sub_embedding, gate = self.experts[name](sub_data)
                    embedding = self._zero_embedding(batch_size, device)
                    embedding.index_copy_(0, run_idx.to(embedding.device), sub_embedding)
                else:
                    embedding, gate = self.experts[name](batch_dict[name])
                executed_experts.append(name)
                all_gates[name] = gate
                executed_col = torch.zeros(batch_size, device=device, dtype=torch.float32)
                executed_col.index_fill_(0, run_idx, 1.0)
                executed_count = int(run_idx.numel())
            else:
                embedding = self._zero_embedding(batch_size, device)
                skipped_experts.append(name)
                executed_col = torch.zeros(batch_size, device=device, dtype=torch.float32)
                executed_count = 0
            semantic_embedding = (
                embedding * presence_mask[:, expert_idx].unsqueeze(-1)
                if self.presence_mask_enabled
                else embedding
            )
            expert_embeddings.append(semantic_embedding)
            expert_embedding_dict[name] = semantic_embedding
            executed_mask_columns.append(executed_col)
            executed_sample_counts[name] = executed_count
            skipped_sample_counts[name] = batch_size - executed_count

        execution_mask = torch.stack(executed_mask_columns, dim=1).contiguous()
        legacy_batch_execution_mask = (
            execution_mask.any(dim=0, keepdim=True)
            .to(dtype=execution_mask.dtype)
            .expand_as(execution_mask)
        )
        if self._explicit_presence_controls:
            total_sparse_mask = presence_mask if self.presence_mask_enabled else torch.ones_like(presence_mask)
        elif self.sparse_mask_mode == "presence_mask":
            total_sparse_mask = presence_mask
        elif self.sparse_mask_mode == "batch_skip_only":
            total_sparse_mask = legacy_batch_execution_mask
        else:
            total_sparse_mask = torch.ones_like(presence_mask)

        if self.use_flow_features:
            flow_input = batch_dict["flow_stats"]
            if flow_input.dim() == 3 and flow_input.shape[1] == 1:
                flow_input = flow_input.squeeze(1)
            flow_embedding = self.flow_stats_embedder(flow_input)
            flow_embedding = self.flow_output_norm(flow_embedding)
            expert_embeddings.append(flow_embedding)
            expert_embedding_dict["Flow_Features_Block"] = flow_embedding
            flow_presence = torch.ones(batch_size, 1, device=device, dtype=total_sparse_mask.dtype)
            total_sparse_mask = torch.cat([total_sparse_mask, flow_presence], dim=1)

        if not expert_embeddings:
            raise ValueError("No expert produced embeddings.")

        z_concat = torch.cat(expert_embeddings, dim=1)
        gating_logits = self.gating_network(z_concat)
        self._latest_router_logits = gating_logits
        self._latest_router_presence_mask = total_sparse_mask.detach()
        expert_weights = torch.sigmoid(gating_logits)
        if self.training and self.expert_gate_noise_std > 0.0:
            noise = torch.randn_like(expert_weights) * self.expert_gate_noise_std
            expert_weights = torch.clamp(expert_weights + noise, 0.0, 1.0)

        expert_weights = expert_weights * total_sparse_mask
        if self.renormalize_sparse_weights:
            denom = expert_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            expert_weights = expert_weights / denom

        self._latest_expert_weights = expert_weights.detach()

        stacked = torch.stack(expert_embeddings, dim=1)
        weighted_sum = torch.sum(stacked * expert_weights.unsqueeze(-1), dim=1)
        logits = self._compute_output_logits(weighted_sum, batch_dict)

        if self.collect_runtime_stats:
            active_counts = presence_mask.sum(dim=1).detach()
            self._latest_sparse_stats = {
            "executed_experts": executed_experts,
            "skipped_experts": skipped_experts,
            "num_experts_total": int(len(self.gnn_expert_names)),
            "num_experts_executed": int(len(executed_experts)),
            "num_experts_skipped": int(len(skipped_experts)),
            "batch_active_experts_mean": float(active_counts.float().mean().item()) if active_counts.numel() else 0.0,
            "batch_active_experts_min": float(active_counts.min().item()) if active_counts.numel() else 0.0,
            "batch_active_experts_max": float(active_counts.max().item()) if active_counts.numel() else 0.0,
            "presence_skip_ratio": float(len(skipped_experts) / max(1, len(self.gnn_expert_names))),
            "sparse_mask_mode": self.sparse_mask_mode,
            "sparse_dispatch_mode": self.sparse_dispatch_mode,
            "renormalize_sparse_weights": bool(self.renormalize_sparse_weights),
            "presence_mask_enabled": bool(self.presence_mask_enabled),
            "actual_skip_enabled": bool(self.actual_skip_enabled),
            "active_sample_counts": active_sample_counts,
            "executed_sample_count_by_expert": executed_sample_counts,
            "skipped_sample_count_by_expert": skipped_sample_counts,
            "active_sample_ratio_by_expert": {
                name: float(count / max(1, batch_size))
                for name, count in active_sample_counts.items()
            },
            }
        else:
            self._latest_sparse_stats = {
                "collection_disabled": True,
                "sparse_mask_mode": self.sparse_mask_mode,
                "sparse_dispatch_mode": self.sparse_dispatch_mode,
            }

        moe_details = None
        if return_moe_details:
            ordered_names = list(self.gnn_expert_names)
            if self.use_flow_features:
                ordered_names.append("Flow_Features_Block")
            moe_details = {
                "expert_names": ordered_names,
                "expert_embeddings": expert_embedding_dict,
                "expert_weights": expert_weights,
                "total_sparse_mask": total_sparse_mask,
                "weighted_contributions": stacked * expert_weights.unsqueeze(-1),
            }

        if return_packet_repr and return_expert_embeddings and return_moe_details:
            return logits, all_gates, weighted_sum, expert_embedding_dict, moe_details
        if return_packet_repr and return_expert_embeddings:
            return logits, all_gates, weighted_sum, expert_embedding_dict
        if return_packet_repr and return_moe_details:
            return logits, all_gates, weighted_sum, moe_details
        if return_packet_repr:
            return logits, all_gates, weighted_sum
        if return_expert_embeddings and return_moe_details:
            return logits, all_gates, expert_embedding_dict, moe_details
        if return_expert_embeddings:
            return logits, all_gates, expert_embedding_dict
        if return_moe_details:
            return logits, all_gates, moe_details
        return logits, all_gates

    def get_sparse_stats(self) -> Dict[str, Any]:
        return dict(self._latest_sparse_stats)
