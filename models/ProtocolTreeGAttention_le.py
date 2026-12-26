import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from models.FieldEmbedding import FieldEmbedding
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Any
import pandas as pd


NO_DECAY_KEYWORDS = (
    "bias",
    "missing_token",
    "ssl_mask_token",
    "feature_mask_logits",
    "abstract_node_embeddings",
    "freqs",
    "norm",
    "_ln",
)


def is_no_weight_decay_parameter(name: str, param: torch.Tensor) -> bool:
    lower = str(name).lower()
    if param.ndim <= 1 or lower.endswith(".bias"):
        return True
    return any(token in lower for token in NO_DECAY_KEYWORDS)


def build_stabilized_adamw_groups(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
    *,
    base_lr: float,
    weight_decay: float,
    no_decay_gates: bool = False,
    router_lr_multiplier: float = 1.0,
    expert_lr_multiplier: float = 1.0,
    shared_embedding_lr_multiplier: float = 1.0,
) -> List[Dict[str, Any]]:
    """Build AdamW parameter groups with optional gate/embedding zero-weight-decay protection."""
    buckets: Dict[Tuple[str, float, float], List[nn.Parameter]] = {}
    group_names: Dict[Tuple[str, float, float], str] = {}
    seen: set[int] = set()
    for name, param in named_parameters:
        if id(param) in seen:
            continue
        seen.add(id(param))
        parts = str(name).split(".")
        if parts[0] == "gating_network":
            role = "moe_gating"
            lr_val = float(base_lr) * float(router_lr_multiplier)
        elif parts[0] == "experts":
            role = "experts"
            lr_val = float(base_lr) * float(expert_lr_multiplier)
        elif parts[0] == "shared_field_embedder":
            role = "shared_embedding"
            lr_val = float(base_lr) * float(shared_embedding_lr_multiplier)
        else:
            role = "classifier"
            lr_val = float(base_lr)
        wd_val = 0.0 if (no_decay_gates and is_no_weight_decay_parameter(name, param)) else float(weight_decay)
        key = (role, lr_val, wd_val)
        buckets.setdefault(key, []).append(param)
        group_names[key] = f"{role}{'_no_wd' if wd_val == 0.0 and no_decay_gates else ''}"

    groups: List[Dict[str, Any]] = []
    for key, params in buckets.items():
        role, lr_val, wd_val = key
        groups.append(
            {
                "params": params,
                "lr": lr_val,
                "initial_lr": lr_val,
                "base_lr": lr_val,
                "weight_decay": wd_val,
                "group_name": group_names[key],
                "logical_group": role,
            }
        )
    return groups


class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced Focal Loss (`-alpha_y * (1 - p_y)^gamma * log(p_y)`) for small-sample tail classes."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        reduction: str = "mean",
    ):
        super().__init__()
        self.register_buffer("alpha", alpha.float() if alpha is not None else None)
        self.gamma = float(gamma)
        self.reduction = str(reduction)

    @staticmethod
    def compute_alpha_from_flow_labels(
        flow_ids: torch.Tensor,
        packet_labels: torch.Tensor,
        num_classes: int,
        *,
        min_weight: float = 0.25,
        max_weight: float = 4.0,
    ) -> torch.Tensor:
        fids = flow_ids.detach().cpu().numpy()
        lbls = packet_labels.detach().cpu().numpy()
        _, first_idx = np.unique(fids, return_index=True)
        flow_lbls = lbls[first_idx]
        counts = np.bincount(flow_lbls.astype(np.int64), minlength=int(num_classes)).astype(np.float64)
        total = max(float(counts.sum()), 1.0)
        raw = np.sqrt(total / (float(num_classes) * np.maximum(counts, 1.0)))
        clipped = np.clip(raw, float(min_weight), float(max_weight))
        clipped = clipped / max(float(clipped.mean()), 1e-6)
        return torch.tensor(clipped, dtype=torch.float32)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            alpha = self.alpha.to(device=logits.device, dtype=loss.dtype)
            loss = alpha[targets] * loss
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


class DirectionAwareFlowReadout(nn.Module):
    """Width-projectable 5-view direction- and informative-packet-aware flow readout (`D -> D/2 -> 5*D/2 -> D -> C`)."""

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        dropout_rate: float = 0.1,
        max_packets_per_flow: int = 32,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pool_dim = max(4, self.hidden_dim // 2)
        self.num_classes = int(num_classes)
        self.dropout_rate = float(dropout_rate)
        self.max_packets_per_flow = max(1, int(max_packets_per_flow))

        self.repr_ln = nn.LayerNorm(self.hidden_dim)
        self.dir_proj = nn.Linear(3, self.hidden_dim, bias=False)
        nn.init.normal_(self.dir_proj.weight, mean=0.0, std=0.02)

        self.pkt_fc1 = nn.Linear(self.hidden_dim, self.pool_dim)
        self.pkt_ln1 = nn.LayerNorm(self.pool_dim)
        self.pkt_drop = nn.Dropout(p=self.dropout_rate)
        self.pkt_fc2 = nn.Linear(self.pool_dim, self.pool_dim)

        self.flow_ln = nn.LayerNorm(self.pool_dim * 5)
        self.flow_drop1 = nn.Dropout(p=self.dropout_rate)
        self.flow_fc1 = nn.Linear(self.pool_dim * 5, self.hidden_dim)
        self.flow_drop2 = nn.Dropout(p=self.dropout_rate)
        self.flow_fc2 = nn.Linear(self.hidden_dim, self.num_classes)

    @staticmethod
    def _masked_amax(
        h: torch.Tensor,
        inverse: torch.Tensor,
        mask: torch.Tensor,
        num_flows: int,
    ) -> torch.Tensor:
        out = torch.full((num_flows, h.size(1)), float("-inf"), dtype=h.dtype, device=h.device)
        if mask.any():
            idx = inverse[mask].unsqueeze(-1).expand(-1, h.size(1))
            out.scatter_reduce_(0, idx, h[mask], reduce="amax", include_self=True)
        inf_rows = torch.isinf(out)
        if inf_rows.any():
            out = out.masked_fill(inf_rows, 0.0)
        return out

    def forward(
        self,
        packet_repr: torch.Tensor,
        flow_ids: Optional[torch.Tensor] = None,
        packet_dir: Optional[torch.Tensor] = None,
        packet_positions: Optional[torch.Tensor] = None,
        informative_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_pkts = int(packet_repr.size(0))
        dev_type = packet_repr.device.type if packet_repr.device.type in {"cuda", "cpu"} else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            r = self.repr_ln(packet_repr.float())
            if flow_ids is None:
                flow_ids_eff = torch.arange(n_pkts, device=r.device, dtype=torch.long)
            else:
                flow_ids_eff = flow_ids.to(device=r.device, dtype=torch.long)

            d_sign = (
                packet_dir.to(device=r.device, dtype=r.dtype)
                if packet_dir is not None
                else torch.ones(n_pkts, device=r.device, dtype=r.dtype)
            )
            p_pos = (
                packet_positions.to(device=r.device, dtype=r.dtype)
                if packet_positions is not None
                else torch.zeros(n_pkts, device=r.device, dtype=r.dtype)
            )
            denom = math.log(float(self.max_packets_per_flow) + 1.0)
            pos_ctx = torch.stack(
                [
                    d_sign,
                    torch.log1p(p_pos.clamp_min(0.0)) / max(denom, 1.0),
                    (p_pos < 8.0).to(dtype=r.dtype),
                ],
                dim=-1,
            )
            x_ctx = r + self.dir_proj(pos_ctx)
            h = F.gelu(self.pkt_ln1(self.pkt_fc1(x_ctx)))
            h = F.gelu(self.pkt_fc2(self.pkt_drop(h)))

            unique_flows, inv = torch.unique(flow_ids_eff, sorted=False, return_inverse=True)
            num_flows = int(unique_flows.numel())
            if num_flows == 0:
                empty_logits = torch.empty((0, self.num_classes), device=r.device, dtype=r.dtype)
                return empty_logits, empty_logits, inv, r

            all_mask = torch.ones(n_pkts, dtype=torch.bool, device=r.device)
            max_all = self._masked_amax(h, inv, all_mask, num_flows)
            max_pos = self._masked_amax(h, inv, d_sign > 0.0, num_flows)
            max_neg = self._masked_amax(h, inv, d_sign < 0.0, num_flows)
            max_early = self._masked_amax(h, inv, p_pos < 8.0, num_flows)

            sum_all = torch.zeros((num_flows, h.size(1)), dtype=h.dtype, device=h.device)
            sum_all.index_add_(0, inv, h)
            cnt_all = torch.bincount(inv, minlength=num_flows).clamp_min(1).to(h.dtype).unsqueeze(-1)
            mean_all = sum_all / cnt_all

            if informative_mask is not None:
                info_m = informative_mask.to(device=r.device, dtype=torch.bool)
                if info_m.any():
                    sum_info = torch.zeros((num_flows, h.size(1)), dtype=h.dtype, device=h.device)
                    inv_info = inv[info_m]
                    sum_info.index_add_(0, inv_info, h[info_m])
                    cnt_info = torch.bincount(inv_info, minlength=num_flows).to(h.dtype).unsqueeze(-1)
                    mean_view = torch.where(cnt_info > 0.0, sum_info / cnt_info.clamp_min(1.0), mean_all)
                else:
                    mean_view = mean_all
            else:
                mean_view = mean_all

            pooled = torch.cat([max_all, max_pos, max_neg, max_early, mean_view], dim=-1)
            u_flow = F.gelu(self.flow_fc1(self.flow_drop1(self.flow_ln(pooled))))
            flow_logits = self.flow_fc2(self.flow_drop2(u_flow))
            broadcast_pkt_logits = flow_logits.index_select(0, inv)
            return broadcast_pkt_logits, flow_logits, inv, r


def score_flow_readout_hidden_channels(head: DirectionAwareFlowReadout) -> torch.Tensor:
    """Return L2 channel importance scores [D] from DirectionAwareFlowReadout."""
    scores = torch.zeros(int(head.hidden_dim), dtype=torch.float64)
    scores += head.repr_ln.weight.detach().float().cpu().pow(2).double()
    scores += head.dir_proj.weight.detach().float().cpu().pow(2).sum(dim=1).double()
    scores += head.pkt_fc1.weight.detach().float().cpu().pow(2).sum(dim=0).double()
    scores += head.flow_fc1.weight.detach().float().cpu().pow(2).sum(dim=1).double()
    scores += head.flow_fc2.weight.detach().float().cpu().pow(2).sum(dim=0).double()
    return scores


def project_flow_readout_head(
    student_head: DirectionAwareFlowReadout,
    teacher_head: DirectionAwareFlowReadout,
    hidden_idx: torch.Tensor,
) -> List[int]:
    """Project all parameters of DirectionAwareFlowReadout from teacher width D_t to student width D_s."""
    dev = next(teacher_head.parameters()).device
    h_idx = hidden_idx.to(device=dev, dtype=torch.long)
    dp_t = int(teacher_head.pool_dim)
    dp_s = int(student_head.pool_dim)
    if dp_s > dp_t:
        raise ValueError(f"Student pool_dim={dp_s} cannot exceed teacher pool_dim={dp_t}")

    pool_scores = (
        teacher_head.pkt_fc1.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        + teacher_head.pkt_ln1.weight.detach().float().cpu().pow(2).double()
        + teacher_head.pkt_fc2.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        + teacher_head.pkt_fc2.weight.detach().float().cpu().pow(2).sum(dim=0).double()
        + teacher_head.flow_fc1.weight.detach().float().cpu().view(int(teacher_head.hidden_dim), 5, dp_t).pow(2).sum(dim=(0, 1)).double()
    )
    pool_idx_cpu = torch.topk(pool_scores, k=dp_s, largest=True).indices.sort().values.to(dtype=torch.long)
    pool_idx = pool_idx_cpu.to(device=dev)
    pool_idx_5 = torch.cat([pool_idx + view_i * dp_t for view_i in range(5)], dim=0)

    with torch.no_grad():
        student_head.repr_ln.weight.copy_(teacher_head.repr_ln.weight[h_idx])
        student_head.repr_ln.bias.copy_(teacher_head.repr_ln.bias[h_idx])
        student_head.dir_proj.weight.copy_(teacher_head.dir_proj.weight[h_idx, :])

        student_head.pkt_fc1.weight.copy_(teacher_head.pkt_fc1.weight[pool_idx][:, h_idx])
        student_head.pkt_fc1.bias.copy_(teacher_head.pkt_fc1.bias[pool_idx])
        student_head.pkt_ln1.weight.copy_(teacher_head.pkt_ln1.weight[pool_idx])
        student_head.pkt_ln1.bias.copy_(teacher_head.pkt_ln1.bias[pool_idx])
        student_head.pkt_fc2.weight.copy_(teacher_head.pkt_fc2.weight[pool_idx][:, pool_idx])
        student_head.pkt_fc2.bias.copy_(teacher_head.pkt_fc2.bias[pool_idx])

        student_head.flow_ln.weight.copy_(teacher_head.flow_ln.weight[pool_idx_5])
        student_head.flow_ln.bias.copy_(teacher_head.flow_ln.bias[pool_idx_5])
        student_head.flow_fc1.weight.copy_(teacher_head.flow_fc1.weight[h_idx][:, pool_idx_5])
        student_head.flow_fc1.bias.copy_(teacher_head.flow_fc1.bias[h_idx])
        student_head.flow_fc2.weight.copy_(teacher_head.flow_fc2.weight[:, h_idx])
        student_head.flow_fc2.bias.copy_(teacher_head.flow_fc2.bias)

    return [int(x) for x in pool_idx_cpu.tolist()]


# ============================================================
# 1️⃣  PTGAMiniExpert  （未改动）
# ============================================================

# class PTGAMiniExpert(nn.Module):

#     def __init__(self,
#                  field_embedder: FieldEmbedding,
#                  node_fields_list: List[str],
#                  edge_index: torch.Tensor,
#                  hidden_dim: int = 128,
#                  num_heads: int = 4,
#                  dropout_rate: float = 0.3):

#         super().__init__()

#         self.field_embedder = field_embedder
#         self.hidden_dim = hidden_dim
#         self.dropout_rate = dropout_rate
#         self.node_fields = node_fields_list

#         self.register_buffer('edge_index', edge_index)

#         self.aligners = nn.ModuleDict()
#         unique_dims = set()
#         for field_name in self.node_fields:
#             if field_name in self.field_embedder.embedding_slices:
#                 dim = self.field_embedder.embedding_slices[field_name][1] - \
#                       self.field_embedder.embedding_slices[field_name][0]
#                 if dim > 0:
#                     unique_dims.add(dim)

#         for dim in unique_dims:
#             self.aligners[f'aligner_from_{dim}'] = nn.Linear(dim, hidden_dim)

#         self.conv1 = GATConv(hidden_dim, hidden_dim,
#                              heads=num_heads, dropout=dropout_rate)
#         self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim,
#                              heads=1, concat=False, dropout=dropout_rate)

#         num_nodes = len(self.node_fields)
#         initial_logits = torch.full((num_nodes,), 2.2)
#         self.feature_mask_logits = nn.Parameter(initial_logits)
#         self.align_norm = nn.LayerNorm(hidden_dim)
#         self.dummy_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
#         # self.abstract_node_embeddings = nn.Embedding(num_nodes, hidden_dim)

#     def _align_fused(self, embedded_vectors: Dict[str, torch.Tensor]):
#         aligned_vectors = {}
#         vectors_by_dim = defaultdict(list)
#         names_by_dim = defaultdict(list)

#         for name, vec in embedded_vectors.items():
#             dim = vec.shape[-1]
#             if f'aligner_from_{dim}' in self.aligners:
#                 vectors_by_dim[dim].append(vec)
#                 names_by_dim[dim].append(name)

#         for dim, vecs in vectors_by_dim.items():
#             stacked_vecs = torch.stack(vecs, dim=1)
#             aligner = self.aligners[f'aligner_from_{dim}']
#             aligned_stacked = aligner(stacked_vecs)
#             for i, name in enumerate(names_by_dim[dim]):
#                 aligned_vectors[name] = aligned_stacked[:, i, :]

#         return aligned_vectors

#     def forward(self, data):

#         batch_dict = {key: val for key, val in data
#                       if key not in ['edge_index', 'y', 'num_nodes', 'batch', 'ptr']}

#         embedded_vectors = self.field_embedder(batch_dict)
#         aligned_vectors = self._align_fused(embedded_vectors)

#         node_feature_list = []
#         for field_name in self.node_fields:
#             vec = aligned_vectors.get(field_name)
#             if vec is not None:
#                 node_feature_list.append(vec)
#             else:
#                 dummy_vec = self.dummy_token.expand(data.num_graphs, -1)
#                 node_feature_list.append(dummy_vec)

#         stacked_x = torch.stack(node_feature_list, dim=1)
#         stacked_x_normed = self.align_norm(stacked_x)

#         feature_gate = torch.sigmoid(self.feature_mask_logits)
#         mask_for_broadcast = feature_gate.view(1, -1, 1)
#         gated_stacked_x = stacked_x_normed * mask_for_broadcast

#         x = gated_stacked_x.view(-1, self.hidden_dim)

#         edge_index = data.edge_index.to(x.device)
#         batch_idx = data.batch.to(x.device)

#         x = F.dropout(x, p=self.dropout_rate, training=self.training)
#         x = self.conv1(x, edge_index)
#         x = F.elu(x)
#         x = self.conv2(x, edge_index)

#         graph_embedding = global_mean_pool(x, batch_idx)

#         return graph_embedding, feature_gate

class PTGAMiniExpert(nn.Module):
    """
    Per-node abstract token version.
    Each node (including abstract nodes) owns an independent learnable token.
    """

    def __init__(self, 
                 field_embedder: FieldEmbedding, 
                 node_fields_list: List[str],
                 edge_index: torch.Tensor,
                 hidden_dim: int = 128, 
                 num_heads: int = 4, 
                 dropout_rate: float = 0.3,
                 ssl_mask_semantics: str = "zero_legacy",
                 readout_node_indices: Optional[List[int]] = None,
                 node_roles: Optional[Dict[str, str]] = None,
                 enforce_node_roles: bool = False):
        
        super().__init__()
        
        self.field_embedder = field_embedder
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.node_fields = list(node_fields_list)
        self.num_nodes = len(self.node_fields)
        self.node_roles = dict(node_roles) if node_roles is not None else None
        self.enforce_node_roles = bool(enforce_node_roles) and (self.node_roles is not None)
        self.readout_node_indices = (
            list(range(self.num_nodes))
            if readout_node_indices is None
            else [int(i) for i in readout_node_indices]
        )
        self.ssl_mask_semantics = str(ssl_mask_semantics).strip().lower()
        if self.ssl_mask_semantics not in {"zero_legacy", "explicit_token"}:
            raise ValueError(
                f"unsupported SSL mask semantics: {self.ssl_mask_semantics!r}"
            )
        if self.ssl_mask_semantics == "explicit_token":
            self.ssl_mask_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.01)
        else:
            self.register_parameter("ssl_mask_token", None)

        self.register_buffer('edge_index', edge_index)

        # ============================================================
        # 1️⃣  为所有节点创建独立 token（核心修改）
        # ============================================================
        self.abstract_node_embeddings = nn.Embedding(
            num_embeddings=self.num_nodes,
            embedding_dim=hidden_dim
        )

        nn.init.normal_(self.abstract_node_embeddings.weight, mean=0.0, std=0.01)

        # ============================================================
        # 2️⃣  对齐层（保持不变）
        # ============================================================
        self.aligners = nn.ModuleDict()
        unique_dims = set()

        for field_name in self.node_fields:
            if field_name in self.field_embedder.embedding_slices:
                dim = (
                    self.field_embedder.embedding_slices[field_name][1]
                    - self.field_embedder.embedding_slices[field_name][0]
                )
                if dim > 0:
                    unique_dims.add(dim)

        for dim in unique_dims:
            self.aligners[f'aligner_from_{dim}'] = nn.Linear(dim, hidden_dim)

        # ============================================================
        # 3️⃣  GAT layers
        # ============================================================
        self.conv1 = GATConv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout_rate)
        self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout_rate)

        # ============================================================
        # 4️⃣  Feature mask
        # ============================================================
        initial_logits = torch.full((self.num_nodes,), 2.2)
        self.feature_mask_logits = nn.Parameter(initial_logits)

        self.align_norm = nn.LayerNorm(hidden_dim)

    # ================================================================
    # 对齐函数（保持不变）
    # ================================================================
    def _align_fused(self, embedded_vectors: Dict[str, torch.Tensor]):
        aligned_vectors = {}
        vectors_by_dim = defaultdict(list)
        names_by_dim = defaultdict(list)
        
        for name, vec in embedded_vectors.items():
            dim = vec.shape[-1]
            if f'aligner_from_{dim}' in self.aligners:
                vectors_by_dim[dim].append(vec)
                names_by_dim[dim].append(name)
        
        for dim, vecs in vectors_by_dim.items():
            stacked_vecs = torch.stack(vecs, dim=1)
            aligner = self.aligners[f'aligner_from_{dim}']
            aligned_stacked = aligner(stacked_vecs)
            for i, name in enumerate(names_by_dim[dim]):
                aligned_vectors[name] = aligned_stacked[:, i, :]
        
        return aligned_vectors

    # ================================================================
    # Forward
    # ================================================================
    def forward(self, data):

        batch_dict = {
            key: val
            for key, val in data
            if key not in [
                'edge_index',
                'y',
                'num_nodes',
                'batch',
                'ptr',
                'ssl_field_mask',
                'ssl_field_mask_names',
                'original_graph_indices',
                'original_graph_count',
            ]
        }
        if self.enforce_node_roles and self.node_roles is not None:
            batch_dict = {
                key: val
                for key, val in batch_dict.items()
                if self.node_roles.get(key) == "physical"
            }

        embedded_vectors = self.field_embedder(batch_dict)
        aligned_vectors = self._align_fused(embedded_vectors)

        # Compatible with both PyG `Batch` and custom batched `Data`.
        if hasattr(data, 'num_graphs'):
            B = data.num_graphs
        elif hasattr(data, 'y') and data.y is not None:
            B = int(data.y.size(0))
        elif hasattr(data, 'batch') and data.batch is not None and data.batch.numel() > 0:
            B = int(data.batch.max().item()) + 1
        else:
            raise ValueError("Cannot infer batch size from input data.")
        device = next(self.parameters()).device

        ssl_mask_by_field: Dict[str, torch.Tensor] = {}
        if self.ssl_mask_semantics == "explicit_token":
            mask_matrix = getattr(data, "ssl_field_mask", None)
            mask_names = getattr(data, "ssl_field_mask_names", None)
            if mask_matrix is not None or mask_names is not None:
                if not torch.is_tensor(mask_matrix) or mask_matrix.dim() != 2:
                    raise ValueError("ssl_field_mask must be a rank-2 tensor")
                names = [str(name) for name in (mask_names or [])]
                if int(mask_matrix.size(0)) != B or int(mask_matrix.size(1)) != len(names):
                    raise ValueError("ssl_field_mask shape does not match batch/name metadata")
                ssl_mask_by_field = {
                    name: mask_matrix[:, index].to(device=device, dtype=torch.bool)
                    for index, name in enumerate(names)
                }

        node_feature_list = []

        # ============================================================
        # 核心逻辑：per-node token
        # ============================================================
        for node_idx, field_name in enumerate(self.node_fields):

            vec = aligned_vectors.get(field_name)
            if self.enforce_node_roles and self.node_roles is not None:
                if self.node_roles.get(field_name) == "physical" and vec is None:
                    raise ValueError(f"Physical node {field_name!r} is missing field embedding in batch")

            if vec is not None:
                field_mask = ssl_mask_by_field.get(field_name)
                if field_mask is not None:
                    token = self.ssl_mask_token.expand(B, -1)
                    vec = torch.where(field_mask.unsqueeze(-1), token, vec)
                node_feature_list.append(vec)
            else:
                token = self.abstract_node_embeddings(
                    torch.tensor(node_idx, device=device)
                )
                token = token.unsqueeze(0).expand(B, -1)
                node_feature_list.append(token)

        stacked_x = torch.stack(node_feature_list, dim=1)  # [B, N, D]
        stacked_x = self.align_norm(stacked_x)

        feature_gate = torch.sigmoid(self.feature_mask_logits)
        mask = feature_gate.view(1, -1, 1)
        stacked_x = stacked_x * mask

        x = stacked_x.view(-1, self.hidden_dim)

        edge_index = data.edge_index.to(device)
        batch_idx = data.batch.to(device)

        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.conv2(x, edge_index)

        if len(self.readout_node_indices) == self.num_nodes:
            graph_embedding = global_mean_pool(x, batch_idx, size=B)
        else:
            sel = torch.tensor(self.readout_node_indices, device=device, dtype=torch.long)
            graph_embedding = x.view(B, self.num_nodes, self.hidden_dim).index_select(1, sel).mean(dim=1)

        return graph_embedding, feature_gate


# ============================================================
# 2️⃣  HierarchicalMoE  （核心修改）
# ============================================================

class HierarchicalMoE(nn.Module):

    def __init__(self,
                 config_path: str,
                 vocab_path: str,
                 num_classes: int,
                 expert_graph_info: Dict[str, Dict],
                 use_flow_features: bool = False,
                 num_flow_features: int = 0,
                 hidden_dim: int = 128,
                 num_heads: int = 4,
                 dropout_rate: float = 0.3,
                 expert_gate_noise_std: float = 0.0,
                 ssl_mask_semantics: str = "zero_legacy",
                 numerical_mode: str = "legacy_bn",
                 ngi_salience_mode: str = "legacy_all_sigmoid",
                 ngi_temperature: float = 0.2,
                 flow_readout_mode: str = "legacy_mean_logits",
                 max_packets_per_flow: int = 32,
                 prune_unused_field_embedders: bool = False):

        super().__init__()

        self.use_flow_features = use_flow_features
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.expert_gate_noise_std = float(expert_gate_noise_std)
        self.ssl_mask_semantics = str(ssl_mask_semantics).strip().lower()
        self.numerical_mode = str(numerical_mode).strip().lower()
        self.ngi_salience_mode = str(ngi_salience_mode).strip().lower()
        if self.ngi_salience_mode not in {"legacy_all_sigmoid", "physical_temp_ngi_v2"}:
            raise ValueError(f"Unsupported ngi_salience_mode: {self.ngi_salience_mode!r}")
        self.ngi_temperature = float(max(ngi_temperature, 1e-4))
        self.flow_readout_mode = str(flow_readout_mode).strip().lower()
        if self.flow_readout_mode not in {"legacy_mean_logits", "direction_5view_v2"}:
            raise ValueError(f"Unsupported flow_readout_mode: {self.flow_readout_mode!r}")
        self.max_packets_per_flow = max(1, int(max_packets_per_flow))
        self.prune_unused_field_embedders = bool(prune_unused_field_embedders)

        self.shared_field_embedder = FieldEmbedding(
            config_path,
            vocab_path,
            numerical_mode=self.numerical_mode,
        )

        self.experts = nn.ModuleDict()
        self.expert_node_roles: Dict[str, Dict[str, str]] = {}
        for name, graph_info in expert_graph_info.items():
            real_set = set(str(x) for x in graph_info.get("real_nodes", []))
            roles = dict(graph_info.get("node_roles") or {})
            if not roles:
                roles = {
                    str(n): ("physical" if str(n) in real_set else "abstract")
                    for n in graph_info["all_nodes"]
                }
            self.expert_node_roles[name] = roles
            self.experts[name] = PTGAMiniExpert(
                field_embedder=self.shared_field_embedder,
                node_fields_list=graph_info['all_nodes'],
                edge_index=graph_info['edge_index'],
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                ssl_mask_semantics=self.ssl_mask_semantics,
                readout_node_indices=graph_info.get("readout_node_indices"),
                node_roles=roles,
                enforce_node_roles=bool(graph_info.get("enforce_node_roles", False)),
            )

        self.gnn_expert_names = sorted(list(self.experts.keys()))
        self.num_gnn_experts = len(self.gnn_expert_names)
        self.num_total_experts = self.num_gnn_experts + \
                                 (1 if self.use_flow_features else 0)

        if self.use_flow_features:
            self.flow_stats_embedder = nn.Sequential(
                nn.LayerNorm(num_flow_features),
                nn.Linear(num_flow_features, hidden_dim),
                nn.LeakyReLU(),
                nn.Dropout(p=dropout_rate),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.flow_output_norm = nn.LayerNorm(hidden_dim)

        total_concat_dim = hidden_dim * self.num_total_experts
        gate_mid = max(1, hidden_dim // 2)

        self.gating_network = nn.Sequential(
            nn.Linear(total_concat_dim, gate_mid),
            nn.ReLU(),
            nn.Linear(gate_mid, self.num_total_experts)
        )

        self._latest_expert_weights = None
        self._latest_router_logits: Optional[torch.Tensor] = None
        self._latest_router_presence_mask: Optional[torch.Tensor] = None
        self._latest_flow_logits: Optional[torch.Tensor] = None
        self._latest_flow_inverse: Optional[torch.Tensor] = None
        self._latest_normed_packet_repr: Optional[torch.Tensor] = None

        if self.flow_readout_mode == "direction_5view_v2":
            self.flow_readout_head: Optional[DirectionAwareFlowReadout] = DirectionAwareFlowReadout(
                hidden_dim=self.hidden_dim,
                num_classes=self.num_classes,
                dropout_rate=dropout_rate,
                max_packets_per_flow=self.max_packets_per_flow,
            )
            self.aggregator = None
        else:
            self.flow_readout_head = None
            self.aggregator = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.LeakyReLU(),
                nn.Dropout(p=dropout_rate),
                nn.Linear(hidden_dim * 2, num_classes)
            )

        if self.prune_unused_field_embedders:
            active_phys: set[str] = set()
            for name, roles in self.expert_node_roles.items():
                for node_name, role in roles.items():
                    if role == "physical":
                        active_phys.add(str(node_name))
            self.shared_field_embedder.prune_to_fields(active_phys)

    def _compute_output_logits(
        self,
        weighted_sum: torch.Tensor,
        batch_dict: Mapping[str, Any],
    ) -> torch.Tensor:
        flow_head = getattr(self, "flow_readout_head", None)
        if flow_head is not None:
            broadcast_logits, flow_logits, inv, normed_r = flow_head(
                weighted_sum,
                flow_ids=batch_dict.get("flow_ids"),
                packet_dir=batch_dict.get("packet_dir"),
                packet_positions=batch_dict.get("packet_positions"),
                informative_mask=batch_dict.get("informative_mask"),
            )
            self._latest_flow_logits = flow_logits
            self._latest_flow_inverse = inv
            self._latest_normed_packet_repr = normed_r if self.training else None
            return broadcast_logits
        self._latest_flow_logits = None
        self._latest_flow_inverse = None
        self._latest_normed_packet_repr = None
        assert self.aggregator is not None
        return self.aggregator(weighted_sum)

    def compute_informative_packet_aux_loss(
        self,
        packet_labels: torch.Tensor,
        informative_mask: Optional[torch.Tensor],
        loss_fn: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """Compute zero-extra-parameter auxiliary packet supervision strictly on informative packets."""
        if self.flow_readout_head is None or self._latest_normed_packet_repr is None:
            return packet_labels.new_zeros((), dtype=torch.float32)
        r = self._latest_normed_packet_repr
        if informative_mask is not None:
            mask = informative_mask.to(device=r.device, dtype=torch.bool)
            if not mask.any():
                return r.sum() * 0.0
            r_sel = r[mask]
            y_sel = packet_labels.to(device=r.device)[mask]
        else:
            r_sel = r
            y_sel = packet_labels.to(device=r.device)
        pkt_logits = self.flow_readout_head.flow_fc2(r_sel)
        if loss_fn is not None:
            return loss_fn(pkt_logits.float(), y_sel)
        return F.cross_entropy(pkt_logits.float(), y_sel)

    def compute_router_anticollapse_loss(
        self,
        *,
        z_weight: float = 0.005,
        floor_weight: float = 0.25,
        floor_tau: float = 0.25,
    ) -> torch.Tensor:
        """Sparse-presence-aware router logit z-loss + active utilization floor penalty."""
        u = self._latest_router_logits
        if u is None:
            dev = next(self.parameters()).device
            return torch.zeros((), device=dev, dtype=torch.float32)
        uf = u.float()
        mask = self._latest_router_presence_mask
        if mask is None:
            mask_f = torch.ones_like(uf)
        else:
            mask_f = mask.to(device=uf.device, dtype=torch.float32)
        active_denom = mask_f.sum().clamp_min(1.0)
        z_loss = ((uf ** 2) * mask_f).sum() / active_denom
        g = torch.sigmoid(uf)
        per_exp_counts = mask_f.sum(dim=0)
        active_experts = per_exp_counts > 0.0
        if active_experts.any():
            mean_active_g = (g[:, active_experts] * mask_f[:, active_experts]).sum(dim=0) / per_exp_counts[active_experts].clamp_min(1.0)
            floor_loss = F.relu(float(floor_tau) - mean_active_g).pow(2).mean()
        else:
            floor_loss = uf.new_zeros((), dtype=torch.float32)
        return float(z_weight) * z_loss + float(floor_weight) * floor_loss

    def compute_field_gate_entropy(
        self,
        gates: Optional[Mapping[str, torch.Tensor]] = None,
        *,
        physical_only: bool = True,
    ) -> torch.Tensor:
        """Mean binary Shannon entropy over intra-expert field gates."""
        dev = next(self.parameters()).device
        eps = 1e-7
        terms: List[torch.Tensor] = []
        for name, exp in self.experts.items():
            g = gates[name] if (gates is not None and name in gates) else torch.sigmoid(exp.feature_mask_logits)
            if physical_only and name in self.expert_node_roles:
                roles = self.expert_node_roles[name]
                phys_idx = [i for i, n in enumerate(exp.node_fields) if roles.get(n) == "physical"]
                if phys_idx:
                    g = g[torch.tensor(phys_idx, device=g.device, dtype=torch.long)]
            gf = g.float().clamp(eps, 1.0 - eps)
            terms.append((-(gf * torch.log(gf) + (1.0 - gf) * torch.log(1.0 - gf))).mean())
        if not terms:
            return torch.zeros((), device=dev, dtype=torch.float32)
        return torch.stack(terms).sum()

    # =========================================================
    # Forward
    # =========================================================

    def forward(
        self,
        batch_dict: Dict[str, Any],
        return_packet_repr: bool = False,
        return_expert_embeddings: bool = False,
        return_moe_details: bool = False,
    ):

        expert_embeddings = []
        expert_embedding_dict = {}
        all_gates = {}

        # 1️⃣ GNN experts
        for name in self.gnn_expert_names:
            if name not in batch_dict:
                continue

            embedding, gate = self.experts[name](batch_dict[name])
            expert_embeddings.append(embedding)
            expert_embedding_dict[name] = embedding
            all_gates[name] = gate

        # 2️⃣ Flow expert
        if self.use_flow_features:
            flow_input = batch_dict['flow_stats']
            if flow_input.dim() == 3 and flow_input.shape[1] == 1:
                flow_input = flow_input.squeeze(1)

            flow_embedding = self.flow_stats_embedder(flow_input)
            flow_embedding = self.flow_output_norm(flow_embedding)
            expert_embeddings.append(flow_embedding)
            expert_embedding_dict["Flow_Features_Block"] = flow_embedding

        if not expert_embeddings:
            raise ValueError("No expert produced embeddings.")

        # 3️⃣ 动态 gating
        z_concat = torch.cat(expert_embeddings, dim=1)
        gating_logits = self.gating_network(z_concat)
        self._latest_router_logits = gating_logits
        expert_weights = torch.sigmoid(gating_logits)
        if self.training and self.expert_gate_noise_std > 0.0:
            noise = torch.randn_like(expert_weights) * self.expert_gate_noise_std
            expert_weights = torch.clamp(expert_weights + noise, 0.0, 1.0)

        self._latest_router_presence_mask = torch.ones_like(expert_weights).detach()
        self._latest_expert_weights = expert_weights.detach()

        # 4️⃣ 加权融合
        stacked = torch.stack(expert_embeddings, dim=1)
        weighted_sum = torch.sum(stacked * expert_weights.unsqueeze(-1), dim=1)

        logits = self._compute_output_logits(weighted_sum, batch_dict)

        moe_details = None
        if return_moe_details:
            expert_names = list(expert_embedding_dict)
            total_mask = torch.ones_like(expert_weights)
            moe_details = {
                "expert_names": expert_names,
                "expert_embeddings": expert_embedding_dict,
                "expert_weights": expert_weights,
                "total_sparse_mask": total_mask,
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

    # =========================================================
    # Feature Importance（保持原接口）
    # =========================================================

    def get_feature_importance(
        self,
        mode: Optional[str] = None,
        tau: Optional[float] = None,
    ) -> Dict[str, 'pd.DataFrame']:
        effective_mode = str(mode or self.ngi_salience_mode).strip().lower()
        temp = float(tau if tau is not None else self.ngi_temperature)
        reports = {}

        for name, expert_model in self.experts.items():
            with torch.no_grad():
                raw_gates = torch.sigmoid(expert_model.feature_mask_logits).detach().cpu().numpy()

            nodes = list(expert_model.node_fields)
            if effective_mode == "physical_temp_ngi_v2":
                roles = self.expert_node_roles.get(name, {})
                phys_idx = [i for i, n in enumerate(nodes) if roles.get(n) == "physical"]
                if not phys_idx:
                    phys_idx = list(range(len(nodes)))
                g_phys = raw_gates[phys_idx].astype(np.float64)
                scaled = (g_phys - np.max(g_phys)) / max(temp, 1e-6)
                exp_s = np.exp(scaled)
                ngi_phys = exp_s / np.maximum(exp_s.sum(), 1e-12)
                p_clip = np.clip(ngi_phys, 1e-12, 1.0)
                gcs = float(-np.sum(p_clip * np.log(p_clip)))
                gcr = float(np.log(len(phys_idx)) / max(gcs, 1e-12)) if len(phys_idx) > 1 else 1.0
                df = pd.DataFrame(
                    {
                        "feature_name": [nodes[i] for i in phys_idx],
                        "importance_score": ngi_phys.astype(np.float64),
                        "raw_gate_sigmoid": g_phys,
                        "within_expert_phys_ngi": ngi_phys.astype(np.float64),
                        "uniform_lift": (len(phys_idx) * ngi_phys).astype(np.float64),
                        "expert_phys_gcr": gcr,
                    }
                )
            else:
                df = pd.DataFrame(
                    {
                        "feature_name": nodes,
                        "importance_score": raw_gates,
                    }
                )

            reports[name] = df.sort_values(
                by="importance_score",
                ascending=False,
            ).reset_index(drop=True)

        return reports

    # =========================================================
    # Expert Importance（保持原接口）
    # =========================================================

    def get_expert_importance(self):

        import pandas as pd

        if self._latest_expert_weights is None:
            raise RuntimeError(
                "No forward pass has been executed yet. "
                "Run at least one batch before calling get_expert_importance()."
            )

        # 计算 batch 平均权重
        avg_weights = self._latest_expert_weights.mean(dim=0).cpu().numpy()

        expert_names = list(self.gnn_expert_names)

        if self.use_flow_features:
            expert_names.append("Flow_Features_Block")

        if len(avg_weights) != len(expert_names):
            raise RuntimeError("Mismatch between expert weights and expert names.")

        df = pd.DataFrame({
            'expert_name': expert_names,
            'importance_score': avg_weights
        }).sort_values(
            by='importance_score',
            ascending=False
        ).reset_index(drop=True)

        return df

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import GATConv, global_mean_pool
# from models.FieldEmbedding import FieldEmbedding
# from collections import defaultdict
# from typing import Dict, List, Tuple, Any
# import pandas as pd
# from torch_geometric.data import Data, Batch

# # ==============================================================================
# # 1. “微型专家” (PTGAMiniExpert)
# # ==============================================================================

# class PTGAMiniExpert(nn.Module):
#     """
#     【新】“微型”PTGA专家，专门用于处理一个协议层（如'ip', 'tcp'）的图。
#     它不包含最终的分类器，只负责输出一个固定维度的嵌入向量。
#     """
#     def __init__(self, 
#                  field_embedder: FieldEmbedding, 
#                  node_fields_list: List[str],
#                  edge_index: torch.Tensor,
#                  hidden_dim: int = 128, 
#                  num_heads: int = 4, 
#                  dropout_rate: float = 0.3):
        
#         super().__init__()
        
#         self.field_embedder = field_embedder # 接收【共享的】嵌入器
#         self.hidden_dim = hidden_dim
#         self.dropout_rate = dropout_rate
#         self.node_fields = node_fields_list # 这个专家自己的节点列表
        
#         # 将这个专家的图结构 (edge_index) 注册为模型的缓冲区
#         # 这样它就可以被 .to(device) 自动移动
#         self.register_buffer('edge_index', edge_index)

#         # --- 1. 创建对齐层 (Aligners) ---
#         # (与您之前的逻辑相同，但只为这个专家需要的字段创建)
#         self.aligners = nn.ModuleDict()
#         unique_dims = set()
#         for field_name in self.node_fields:
#             if field_name in self.field_embedder.embedding_slices:
#                 dim = self.field_embedder.embedding_slices[field_name][1] - self.field_embedder.embedding_slices[field_name][0]
#                 if dim > 0:
#                     unique_dims.add(dim)
        
#         for dim in unique_dims:
#             self.aligners[f'aligner_from_{dim}'] = nn.Linear(dim, hidden_dim)

#         # --- 2. 创建GNN层 ---
#         self.conv1 = GATConv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout_rate)
#         self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout_rate)
        
#         # --- 3. 创建“急救”组件 (特征掩码、LayerNorm、哑元) ---
#         num_nodes = len(self.node_fields)
#         initial_logits = torch.full((num_nodes,), 2.2) # 门控默认“打开”
#         # initial_logits = torch.zeros(num_nodes)   # sigmoid = 0.5
#         self.feature_mask_logits = nn.Parameter(initial_logits)
#         self.align_norm = nn.LayerNorm(hidden_dim)
#         self.dummy_token = nn.Parameter(torch.randn(1, self.hidden_dim) * 0.01)

#         self.gating_layer = nn.ModuleDict({
#             field: nn.Linear(self.hidden_dim, 1) for field in self.node_fields
#         })

#     def _align_fused(self, embedded_vectors: Dict[str, torch.Tensor]):
#         """辅助函数：执行高效的“融合对齐”操作。"""
#         # (这个函数与您之前的版本完全相同)
#         aligned_vectors = {}
#         vectors_by_dim = defaultdict(list)
#         names_by_dim = defaultdict(list)
        
#         for name, vec in embedded_vectors.items():
#             dim = vec.shape[-1]
#             if f'aligner_from_{dim}' in self.aligners:
#                 vectors_by_dim[dim].append(vec)
#                 names_by_dim[dim].append(name)
        
#         for dim, vecs in vectors_by_dim.items():
#             stacked_vecs = torch.stack(vecs, dim=1)
#             aligner = self.aligners[f'aligner_from_{dim}']
#             aligned_stacked = aligner(stacked_vecs)
#             for i, name in enumerate(names_by_dim[dim]):
#                 aligned_vectors[name] = aligned_stacked[:, i, :]
#         return aligned_vectors

#     def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Definition of the forward pass for `PTGAMiniExpert`.

#         Args:
#             data (Data): The input data object containing graph information.

#         Returns:
#             Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
#                 - The graph embedding tensor.
#                 - The feature gate tensor.
#         """
        
#         # --- a) 初始嵌入 ---
#         # 【关键】我们只嵌入这个专家关心的、且存在于当前批次中的字段
#         batch_dict = {key: val for key, val in data if key not in ['edge_index', 'y', 'num_nodes', 'batch', 'ptr']}
#         embedded_vectors = self.field_embedder(batch_dict)
        
#         # --- b) 对齐 ---
#         aligned_vectors = self._align_fused(embedded_vectors)
        
#         # --- c) 组装节点特征矩阵 x ---
#         node_feature_list = []
#         for field_name in self.node_fields:
#             vec = aligned_vectors.get(field_name)
#             if vec is not None:
#                 node_feature_list.append(vec)
#             else:
#                 # 【优雅地处理缺失】
#                 # 如果这个包没有某个字段(例如抽象节点, 或真的缺失)，
#                 # 我们使用可学习的“哑元”来填充
#                 dummy_vec = self.dummy_token.expand(data.num_graphs, -1)
#                 node_feature_list.append(dummy_vec)

#         stacked_x = torch.stack(node_feature_list, dim=1) # [B, N, D]
#         stacked_x_normed = self.align_norm(stacked_x)
        
#         # --- d) 应用特征掩码 ---
#         feature_gate = torch.sigmoid(self.feature_mask_logits)

#         # # ===== [NEW] Light Drop-Feature Regularization =====
#         # if self.training:
#         #     drop_prob = 0.05  # 非常保守，推荐从 0.05 开始
#         #     drop_mask = torch.bernoulli(
#         #         torch.full_like(feature_gate, 1.0 - drop_prob)
#         #     )
#         #     feature_gate = feature_gate * drop_mask
#         # # ===================================================

#         mask_for_broadcast = feature_gate.view(1, -1, 1)
#         gated_stacked_x = stacked_x_normed * mask_for_broadcast
        
#         x = gated_stacked_x.view(-1, self.hidden_dim) # [B*N, D]
        
#         # --- e) GNN计算 ---
#         # 【关键】使用这个专家【自己】的图结构
#         # edge_index = self.edge_index.to(x.device) 
#         edge_index = data.edge_index.to(x.device)

#         batch_idx = data.batch.to(x.device)
        
#         x = F.dropout(x, p=self.dropout_rate, training=self.training)
#         x = self.conv1(x, edge_index)
#         x = F.elu(x)
#         x = self.conv2(x, edge_index)
        
#         # --- f) 全局池化 ---
#         # graph_embedding 代表了这个协议层（例如'ip'）的最终语义向量
#         graph_embedding = global_mean_pool(x, batch_idx) # [B, D]
        
#         return graph_embedding, feature_gate

# # ==============================================================================
# # 2. “顶层聚合器” (HierarchicalMoE)
# # ==============================================================================

# class HierarchicalMoE(nn.Module):
#     """
#     【终极架构】
#     一个“分层语义”的专家混合模型。
#     它“拥有”所有微型专家，并负责“聚合”它们的意见，做出最终分类。
#     """
#     def __init__(self, 
#                  config_path: str, 
#                  vocab_path: str, 
#                  num_classes: int, 
#                  expert_graph_info: Dict[str, Dict], # <-- 从Dataset中获取的专家定义
#                  use_flow_features: bool = False,
#                  num_flow_features: int = 0,
#                  hidden_dim: int = 128, 
#                  num_heads: int = 4, 
#                  dropout_rate: float = 0.3):
#         super().__init__()
        
#         self.use_flow_features = use_flow_features
        
#         # --- 1. 创建【唯一】的、将被所有专家【共享】的FieldEmbedding ---
#         self.shared_field_embedder = FieldEmbedding(config_path, vocab_path)
        
#         # --- 2. 创建【所有】的“微型”专家 ---
#         self.experts = nn.ModuleDict()
#         total_embedding_dim = 0
        
#         for name, graph_info in expert_graph_info.items():
#             print(f" -> Initializing expert: '{name}'")
#             self.experts[name] = PTGAMiniExpert(
#                 field_embedder=self.shared_field_embedder,
#                 node_fields_list=graph_info['all_nodes'],
#                 edge_index=graph_info['edge_index'],
#                 hidden_dim=hidden_dim,
#                 num_heads=num_heads,
#                 dropout_rate=dropout_rate
#             )
#             total_embedding_dim += hidden_dim # 每个专家贡献 hidden_dim
#         total_gnn_dim = total_embedding_dim
#         # self.num_gnn_experts = len(self.experts) # 记录 GNN 专家数量

#         # --- 3. 【可选】创建“流特征”嵌入器 ---
#         # self.flow_stats_embedder = None
#         # self.num_flow_experts = 0
#         if self.use_flow_features:
#             if num_flow_features <= 0:
#                 raise ValueError("num_flow_features 必须大于0")
            
#             print(" -> Initializing flow stats embedder...")
#             flow_embed_dim = hidden_dim // 2 # 64
#             # flow_embed_dim = total_embedding_dim // 2
#             # self.flow_stats_embedder = nn.Sequential(
#             #     nn.LayerNorm(num_flow_features), 
#             #     nn.Linear(num_flow_features, 64),
#             #     nn.LeakyReLU(),
#             #     nn.Linear(64, flow_embed_dim)
#             # )

#             self.flow_stats_embedder = nn.Sequential(
#                 nn.LayerNorm(num_flow_features),
#                 nn.Linear(num_flow_features, hidden_dim), # 64 -> 128
#                 nn.LeakyReLU(),
#                 nn.Dropout(p=dropout_rate),
#                 nn.Linear(hidden_dim, hidden_dim * 2), # 新增一层 (128 -> 256)
#                 nn.LeakyReLU(),
#                 nn.Dropout(p=dropout_rate),
#                 nn.Linear(hidden_dim * 2, flow_embed_dim) # 输出 (256 -> 64)
#             )
#             # self.num_flow_experts = 1
#             self.flow_output_norm = nn.LayerNorm(flow_embed_dim)
#             total_embedding_dim += flow_embed_dim # 流特征贡献 flow_embed_dim

#         # --- 2. 【!! 核心修改：独立的归一化层 !!】 ---
        
#         # # a. 为 *所有* GNN 专家的拼接输出创建一个 LayerNorm
#         # self.gnn_output_norm = nn.LayerNorm(total_gnn_dim)
        
#         # # --- 【!! 实施建议 5：专家重要性门控 !!】 ---
#         # num_expert_blocks = 1 + (1 if self.use_flow_features else 0)
#         # self.expert_gate = nn.Parameter(torch.zeros(num_expert_blocks))
#         # print(f" -> Initializing Expert Gate with {num_expert_blocks} weights.")

#         # # --- 4. 创建最终的“聚合器” (一个简单的MLP) ---
#         # print(f" -> Initializing aggregator (input dim: {total_embedding_dim})")
#         # self.aggregator = nn.Sequential(
#         #     # nn.LayerNorm(total_embedding_dim), 
#         #     nn.Linear(total_embedding_dim, hidden_dim * 2), # 放大
#         #     nn.LeakyReLU(),
#         #     nn.Dropout(p=dropout_rate),
#         #     nn.Linear(hidden_dim * 2, num_classes)
#         # )

#         # --- 【!! 核心修改 1：移除 GNN 块归一化 !!】 ---
#         # (我们不再有“融合”的 GNN 块了，所以这个norm必须被删除)
#         # self.gnn_output_norm = nn.LayerNorm(total_gnn_dim)

#         # --- 【!! 核心修改 2：创建“每层”的专家门控 !!】 ---

#         # a. 获取所有 GNN 专家的名字 (并排序，以保证顺序)
#         self.gnn_expert_names = sorted(list(self.experts.keys()))
#         num_gnn_experts = len(self.gnn_expert_names)
#         print(f" -> Found {num_gnn_experts} GNN experts: {self.gnn_expert_names}")

#         # b. 确定总门控数量
#         num_flow_experts = 1 if self.use_flow_features else 0
#         num_total_experts = num_gnn_experts + num_flow_experts

#         # c. 创建门控参数 (例如: 4个GNN + 1个Flow = 5个参数)
#         self.expert_gate = nn.Parameter(torch.zeros(num_total_experts))

#         # d. 存储名称列表，供“get_expert_importance”函数使用
#         self.all_expert_names = self.gnn_expert_names + (["Flow_Features_Block"] if self.use_flow_features else [])
#         print(f" -> Initializing Expert Gate with {num_total_experts} weights for: {self.all_expert_names}")

#         # --- 【!! 核心修改 3：激活 Aggregator 的归一化 !!】 ---
#         print(f" -> Initializing aggregator (input dim: {total_embedding_dim})")
#         self.aggregator = nn.Sequential(
#             # (现在所有专家都已加权，我们在“拼接后”进行一次总归一化)
#             nn.LayerNorm(total_embedding_dim), # <-- 【!! 激活此行 !!】
#             nn.Linear(total_embedding_dim, hidden_dim * 2), # 放大
#             nn.LeakyReLU(),
#             nn.Dropout(p=dropout_rate),
#             nn.Linear(hidden_dim * 2, num_classes)
#         )



#     def forward(self, batch_dict: Dict[str, Any]) -> torch.Tensor:
#         all_gates = {} # 用于特征重要性
#         gated_embeddings_list = [] # 存储“加权后”的专家输出

#         # --- a) 获取所有专家门控权重 ---
#         # 形状: [num_total_experts] (例如: 5个)
#         gate_weights = torch.sigmoid(self.expert_gate)

#         # # ===== Expert-level stochastic gating =====
#         # if self.training:
#         #     drop_prob = 0.1
#         #     expert_drop_mask = torch.bernoulli(
#         #         torch.full_like(gate_weights, 1.0 - drop_prob)
#         #     )
#         #     gate_weights = gate_weights * expert_drop_mask
#         # # =========================================

#         # --- b) GNN 专家处理 (逐个加权) ---

#         # (我们必须按 __init__ 中定义的 gnn_expert_names 顺序迭代)
#         for i, expert_name in enumerate(self.gnn_expert_names):
        
#             # 检查批次中是否有此专家的数据 (例如，非TLS包没有'tls'专家)
#             if expert_name in batch_dict:
#                 expert_model = self.experts[expert_name]
#                 data_for_this_expert = batch_dict[expert_name]
                
#                 # 1. 运行 GNN 专家
#                 embedding, gate = expert_model(data_for_this_expert) # [B, D_hidden]
#                 all_gates[expert_name] = gate # 存储特征门控
                
#                 # 2. 【!! 核心 !!】应用“顶层”专家门控
#                 gated_embedding = embedding * gate_weights[i] # [B, D] * [1]
#                 gated_embeddings_list.append(gated_embedding)

#             else:
#                 # 【!! 健壮性 !!】如果这个专家不存在于批次中
#                 # 我们必须添加一个“零向量占位符”来保持拼接维度
                
#                 # a. 获取输出维度
#                 expert_hidden_dim = self.experts[expert_name].hidden_dim
#                 # b. 获取批次大小 (这有点tricky，我们从'all_gates'借一个)
#                 if not all_gates:
#                     # 如果这是第一个专家，我们必须从 batch_dict 找一个
#                     any_expert_name = next(iter(batch_dict))
#                     batch_size = batch_dict[any_expert_name].num_graphs
#                 else:
#                     # 我们可以从已处理的专家那里安全地获取 B

#                     any_processed_gate = next(iter(all_gates.values()))
#                     # (这不可靠，gate是[N]，不是B)
#                     # 让我们用一个更可靠的方法
#                     any_expert_name = next(iter(batch_dict))
#                     batch_size = batch_dict[any_expert_name].num_graphs

#                 # c. 创建零张量
#                 zero_embedding = torch.zeros(
#                     (batch_size, expert_hidden_dim), 
#                     device=gate_weights.device, 
#                     type=gate_weights.dtype
#                 )
#                 gated_embeddings_list.append(zero_embedding)

#         if not gated_embeddings_list:
#             raise ValueError("没有任何 GNN 专家输出了嵌入向量！")

#         # --- c) 【条件】处理流特征 (逐个加权) ---
#         if self.use_flow_features:
#             if 'flow_stats' not in batch_dict: raise ValueError("...")
            
#             flow_stats_input = batch_dict['flow_stats']
#             if flow_stats_input.dim() == 3 and flow_stats_input.shape[1] == 1:
#                 flow_stats_input = flow_stats_input.squeeze(1)
                
#             # 1. 运行 Flow 专家
#             flow_embedding = self.flow_stats_embedder(flow_stats_input)
#             flow_normed = self.flow_output_norm(flow_embedding) 
            
#             # 2. 【!! 核心 !!】应用“顶层”专家门控 (最后一个门控)
#             flow_gate_weight = gate_weights[-1]
#             gated_flow_embedding = flow_normed * flow_gate_weight
#             gated_embeddings_list.append(gated_flow_embedding)
            
#         # --- d) 最终拼接 & 分类 ---
#         # (现在拼接的是 *所有* 专家的 *加权* 输出)
#         combined_embedding = torch.cat(gated_embeddings_list, dim=1) 
#         # (Aggregator 现在会先执行 LayerNorm)
#         logits = self.aggregator(combined_embedding) 
#         return logits, all_gates
    
#     def get_feature_importance(self) -> Dict[str, pd.DataFrame]:
#         """
#         【新】一个辅助函数，用于分析【所有】专家的特征重要性。
#         """
#         reports = {}
#         for name, expert_model in self.experts.items():
#             with torch.no_grad():
#                 final_mask_weights = torch.sigmoid(expert_model.feature_mask_logits).cpu().numpy()
            
#             feature_importance_df = pd.DataFrame({
#                 'feature_name': expert_model.node_fields,
#                 'importance_score': final_mask_weights
#             })
#             reports[name] = feature_importance_df.sort_values(by='importance_score', ascending=False).reset_index(drop=True)
#         return reports

#     def get_expert_importance(self) -> pd.DataFrame:
#         """
#         【新 - V2版】分析“每层”GNN专家和Flow专家的重要性。
#         """
#         # 1. 获取在 __init__ 中定义的名称列表
#         # (例如: ['eth', 'ip', 'tcp', 'tls', 'Flow_Features_Block'])
#         expert_names = self.all_expert_names

#         # 2. 获取权重
#         with torch.no_grad():
#             final_gate_weights = torch.sigmoid(self.expert_gate).cpu().numpy()

#         # 3. 创建 DataFrame
#         num_weights = len(final_gate_weights)
#         num_names = len(expert_names)

#         if num_weights != num_names:
        
#             raise RuntimeError(f"专家重要性权重({num_weights})与名称({num_names})数量不匹配！")

#         importance_df = pd.DataFrame({
#             'expert_name': expert_names,
#             'importance_score': final_gate_weights
#         })
#         return importance_df.sort_values(by='importance_score', ascending=False).reset_index(drop=True)
