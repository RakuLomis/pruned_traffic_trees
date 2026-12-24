from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import gc
import json

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from models.ProtocolTreeGAttention_le import HierarchicalMoE
from ngi_e2e_full_pipeline import (
    E2EConfig,
    build_distilled_dataloaders,
    load_distilled_teacher_model,
    maybe_float,
    safe_div,
)
from ssl_distill_comparison import (
    estimate_hierarchical_moe_flops,
    maybe_drop_fields_from_batch,
    move_batch_to_device,
    set_loader_epoch,
    set_seed,
    to_jsonable,
)
from utils.flow_batch_components import aggregate_logits_by_flow_tensor
from utils.metrics import calculate_metrics


@dataclass
class LiteJointKDConfig:
    # Existing end-to-end run: this script reuses Phase 2 spec and Phase 3 checkpoint.
    run_dir: str = "./outputs/cstnet_tls_1.3/e2e_run"
    distilled_ckpt_path: Optional[str] = None
    ptgd_spec_path: Optional[str] = None

    dataset_name: str = "cstnet_tls_1.3"
    root_path: str = "./data/processed"
    config_path: str = "./Data/fields_embedding_configs_v1.yaml"
    enabled_layers: Tuple[str, ...] = ("ip", "tcp", "tls")
    use_ip_address: bool = False
    use_mac_address: bool = False
    use_port: bool = False
    drop_field_names: Tuple[str, ...] = ("tls.handshake.extensions_server_name",)

    num_heads: int = 4
    dropout_rate: float = 0.1
    distilled_hidden_dim: int = 32
    student_init_modes: Tuple[str, ...] = ("distilled_channel_projection",)

    # One-dimensional sweeps remain available for isolated ablations.
    run_lambda_emb_sweep: bool = False
    lambda_sweep_d_lite: int = 24
    lambda_emb_sweep_values: Tuple[float, ...] = (0.0, 0.003, 0.01, 0.03)
    run_width_sweep: bool = False
    width_sweep_d_lite_values: Tuple[int, ...] = (4, 8, 16, 20, 24, 28)
    width_sweep_lambda_emb: float = 0.01
    # Focused two-dimensional sweep around the useful Pareto region.
    run_width_lambda_grid_sweep: bool = True
    grid_d_lite_values: Tuple[int, ...] = (16, 20, 24, 28)
    grid_lambda_emb_values: Tuple[float, ...] = (0.02, 0.03, 0.05)
    # Stress-test whether larger embedding KD weights change the decision boundary.
    run_lambda_stress_sweep: bool = True
    lambda_stress_d_lite: int = 24
    lambda_stress_values: Tuple[float, ...] = (0.0, 0.03, 0.1, 0.2)

    # L1: optional short supervised warmup. "head_only" freezes expert backbones.
    l1_modes: Tuple[str, ...] = ("head_only",)
    l1_epochs: int = 3
    l1_lr: float = 5e-4
    l1_use_logits_kd: bool = False
    l1_kd_alpha: float = 0.1

    # L2: joint CE + logits KD + expert embedding KD.
    l2_epochs: int = 100
    l2_lr: float = 2e-4
    kd_alpha: float = 0.2
    kd_temperature: float = 2.0
    normalize_embeddings_list: Tuple[bool, ...] = (False,)
    weight_decay: float = 1e-4

    flow_micro_packets_per_flow: int = 32
    flow_macro_flows_per_batch: int = 32
    batch_size: int = 1024
    enable_flow_centric_batching: bool = True
    num_workers: int = 2
    persistent_workers: bool = True
    prefetch_factor: int = 2
    seed: int = 42


USER_SETTINGS: Dict[str, Any] = {
    "run_dir": "./outputs/cstnet_tls_1.3/e2e_run",
    "distilled_ckpt_path": None,
    "ptgd_spec_path": None,
    "dataset_name": "cstnet_tls_1.3",
    "root_path": "./data/processed",
    "config_path": "./Data/fields_embedding_configs_v1.yaml",
    "enabled_layers": ["ip", "tcp", "tls"],
    "use_ip_address": False,
    "use_mac_address": False,
    "use_port": False,
    "drop_field_names": ["tls.handshake.extensions_server_name"],
    "num_heads": 4,
    "dropout_rate": 0.1,
    "distilled_hidden_dim": 32,
    "student_init_modes": ["distilled_channel_projection"],
    "run_lambda_emb_sweep": False,
    "lambda_sweep_d_lite": 24,
    "lambda_emb_sweep_values": [0.0, 0.003, 0.01, 0.03],
    "run_width_sweep": False,
    "width_sweep_d_lite_values": [4, 8, 16, 20, 24, 28],
    "width_sweep_lambda_emb": 0.01,
    "run_width_lambda_grid_sweep": True,
    "grid_d_lite_values": [16, 20, 24, 28],
    "grid_lambda_emb_values": [0.02, 0.03, 0.05],
    "run_lambda_stress_sweep": True,
    "lambda_stress_d_lite": 24,
    "lambda_stress_values": [0.0, 0.03, 0.1, 0.2],
    "l1_modes": ["head_only"],
    "l1_epochs": 3,
    "l1_lr": 5e-4,
    "l1_use_logits_kd": False,
    "l1_kd_alpha": 0.1,
    "l2_epochs": 100,
    "l2_lr": 2e-4,
    "kd_alpha": 0.2,
    "kd_temperature": 2.0,
    "normalize_embeddings_list": [False],
    "weight_decay": 1e-4,
    "flow_micro_packets_per_flow": 32,
    "flow_macro_flows_per_batch": 32,
    "batch_size": 1024,
    "enable_flow_centric_batching": True,
    "num_workers": 2,
    "persistent_workers": True,
    "prefetch_factor": 2,
    "seed": 42,
}


def build_cfg(settings: Dict[str, Any]) -> LiteJointKDConfig:
    cfg = LiteJointKDConfig()
    for key, value in settings.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    if isinstance(cfg.enabled_layers, list):
        cfg.enabled_layers = tuple(str(x) for x in cfg.enabled_layers)
    if isinstance(cfg.drop_field_names, list):
        cfg.drop_field_names = tuple(str(x) for x in cfg.drop_field_names)
    if isinstance(cfg.student_init_modes, list):
        cfg.student_init_modes = tuple(str(x) for x in cfg.student_init_modes)
    if isinstance(cfg.lambda_emb_sweep_values, list):
        cfg.lambda_emb_sweep_values = tuple(float(x) for x in cfg.lambda_emb_sweep_values)
    if isinstance(cfg.width_sweep_d_lite_values, list):
        cfg.width_sweep_d_lite_values = tuple(int(x) for x in cfg.width_sweep_d_lite_values)
    if isinstance(cfg.grid_d_lite_values, list):
        cfg.grid_d_lite_values = tuple(int(x) for x in cfg.grid_d_lite_values)
    if isinstance(cfg.grid_lambda_emb_values, list):
        cfg.grid_lambda_emb_values = tuple(float(x) for x in cfg.grid_lambda_emb_values)
    if isinstance(cfg.lambda_stress_values, list):
        cfg.lambda_stress_values = tuple(float(x) for x in cfg.lambda_stress_values)
    if isinstance(cfg.l1_modes, list):
        cfg.l1_modes = tuple(str(x) for x in cfg.l1_modes)
    if isinstance(cfg.normalize_embeddings_list, list):
        cfg.normalize_embeddings_list = tuple(bool(x) for x in cfg.normalize_embeddings_list)
    valid_l1_modes = {"none", "head_only", "full"}
    unknown_modes = sorted(set(cfg.l1_modes) - valid_l1_modes)
    if unknown_modes:
        raise ValueError(f"Unsupported l1_modes: {unknown_modes}; expected values from {sorted(valid_l1_modes)}")
    valid_init_modes = {"random", "distilled_channel_projection"}
    unknown_init_modes = sorted(set(cfg.student_init_modes) - valid_init_modes)
    if unknown_init_modes:
        raise ValueError(
            f"Unsupported student_init_modes: {unknown_init_modes}; "
            f"expected values from {sorted(valid_init_modes)}"
        )
    width_values = (
        list(cfg.width_sweep_d_lite_values)
        + [int(cfg.lambda_sweep_d_lite)]
        + list(cfg.grid_d_lite_values)
        + [int(cfg.lambda_stress_d_lite)]
    )
    invalid_widths = sorted({int(x) for x in width_values if int(x) <= 0 or int(x) > int(cfg.distilled_hidden_dim)})
    if invalid_widths:
        raise ValueError(
            f"Lite widths must be within [1, {cfg.distilled_hidden_dim}], got: {invalid_widths}"
        )
    return cfg


def build_sweep_trials(cfg: LiteJointKDConfig) -> List[Dict[str, Any]]:
    """Build configured sweeps and merge trials shared by multiple sweeps."""
    merged: Dict[Tuple[int, str, str, float, bool], Dict[str, Any]] = {}

    def add_trial(
        sweep_name: str,
        d_lite: int,
        lambda_emb: float,
        student_init_mode: str,
        l1_mode: str,
        normalize_embeddings: bool,
    ) -> None:
        key = (
            int(d_lite),
            str(student_init_mode),
            str(l1_mode),
            float(lambda_emb),
            bool(normalize_embeddings),
        )
        if key not in merged:
            merged[key] = {
                "sweep_names": [],
                "d_lite": int(d_lite),
                "student_init_mode": str(student_init_mode),
                "l1_mode": str(l1_mode),
                "lambda_emb": float(lambda_emb),
                "normalize_embeddings": bool(normalize_embeddings),
            }
        merged[key]["sweep_names"].append(str(sweep_name))

    for init_mode in cfg.student_init_modes:
        for l1_mode in cfg.l1_modes:
            for normalize_embeddings in cfg.normalize_embeddings_list:
                if cfg.run_lambda_emb_sweep:
                    for lambda_emb in cfg.lambda_emb_sweep_values:
                        add_trial(
                            "lambda_emb_sweep",
                            cfg.lambda_sweep_d_lite,
                            lambda_emb,
                            init_mode,
                            l1_mode,
                            normalize_embeddings,
                        )
                if cfg.run_width_sweep:
                    for d_lite in cfg.width_sweep_d_lite_values:
                        add_trial(
                            "width_sweep",
                            d_lite,
                            cfg.width_sweep_lambda_emb,
                            init_mode,
                            l1_mode,
                            normalize_embeddings,
                        )
                if cfg.run_width_lambda_grid_sweep:
                    for d_lite in cfg.grid_d_lite_values:
                        for lambda_emb in cfg.grid_lambda_emb_values:
                            add_trial(
                                "width_lambda_grid_sweep",
                                d_lite,
                                lambda_emb,
                                init_mode,
                                l1_mode,
                                normalize_embeddings,
                            )
                if cfg.run_lambda_stress_sweep:
                    for lambda_emb in cfg.lambda_stress_values:
                        add_trial(
                            "lambda_stress_sweep",
                            cfg.lambda_stress_d_lite,
                            lambda_emb,
                            init_mode,
                            l1_mode,
                            normalize_embeddings,
                        )
    return list(merged.values())


def make_base_cfg(cfg: LiteJointKDConfig, hidden_dim: int) -> E2EConfig:
    base = E2EConfig()
    base.dataset_name = cfg.dataset_name
    base.root_path = cfg.root_path
    base.config_path = cfg.config_path
    base.enabled_layers = cfg.enabled_layers
    base.use_ip_address = cfg.use_ip_address
    base.use_mac_address = cfg.use_mac_address
    base.use_port = cfg.use_port
    base.student_hidden_dim = int(hidden_dim)
    base.num_heads = cfg.num_heads
    base.dropout_rate = cfg.dropout_rate
    base.flow_micro_packets_per_flow = cfg.flow_micro_packets_per_flow
    base.flow_macro_flows_per_batch = cfg.flow_macro_flows_per_batch
    base.batch_size = cfg.batch_size
    base.enable_flow_centric_batching = cfg.enable_flow_centric_batching
    base.num_workers = cfg.num_workers
    base.persistent_workers = cfg.persistent_workers
    base.prefetch_factor = cfg.prefetch_factor
    base.seed = cfg.seed
    return base


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def kd_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    t = max(float(temperature), 1e-6)
    teacher_prob = F.softmax(teacher_logits / t, dim=1)
    student_log_prob = F.log_softmax(student_logits / t, dim=1)
    return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (t * t)


class ExpertLinearProjector(nn.Module):
    """Training-only expert projectors. They are excluded from deploy checkpoints."""

    def __init__(self, expert_names: List[str], student_dim: int, teacher_dim: int):
        super().__init__()
        self.projectors = nn.ModuleDict({
            name: nn.Linear(int(student_dim), int(teacher_dim))
            for name in expert_names
        })

    def forward(self, student_embeddings: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            name: self.projectors[name](embedding)
            for name, embedding in student_embeddings.items()
            if name in self.projectors
        }


def _topk_indices(scores: torch.Tensor, keep: int) -> torch.Tensor:
    keep = min(int(keep), int(scores.numel()))
    if keep <= 0:
        raise ValueError("Projection must keep at least one channel.")
    # Sorting the selected indices preserves the teacher channel order.
    return torch.topk(scores.detach().float().cpu(), k=keep, largest=True).indices.sort().values


def _expanded_head_indices(indices: torch.Tensor, teacher_dim: int, num_heads: int) -> torch.Tensor:
    return torch.cat([indices + head * int(teacher_dim) for head in range(int(num_heads))])


def compute_hidden_channel_scores(teacher: HierarchicalMoE) -> torch.Tensor:
    """Aggregate teacher channel energy using tensors whose axes represent hidden channels."""
    d_teacher = int(teacher.hidden_dim)
    scores = torch.zeros(d_teacher, dtype=torch.float64)
    for expert in teacher.experts.values():
        scores += expert.abstract_node_embeddings.weight.detach().float().cpu().pow(2).sum(dim=0).double()
        scores += expert.align_norm.weight.detach().float().cpu().pow(2).double()
        for aligner in expert.aligners.values():
            scores += aligner.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        conv1 = expert.conv1
        scores += conv1.lin.weight.detach().float().cpu().pow(2).sum(dim=0).double()
        scores += conv1.lin.weight.detach().float().cpu().view(int(conv1.heads), d_teacher, d_teacher).pow(2).sum(dim=(0, 2)).double()
        scores += conv1.att_src.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
        scores += conv1.att_dst.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
        conv2 = expert.conv2
        scores += conv2.lin.weight.detach().float().cpu().pow(2).sum(dim=1).double()
        scores += conv2.lin.weight.detach().float().cpu().view(d_teacher, int(conv1.heads), d_teacher).pow(2).sum(dim=(0, 1)).double()
        scores += conv2.att_src.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
        scores += conv2.att_dst.detach().float().cpu().pow(2).sum(dim=(0, 1)).double()
    scores += teacher.aggregator[0].weight.detach().float().cpu().pow(2).double()
    scores += teacher.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=0).double()
    return scores


def _copy_exact_shape_parameters(student: nn.Module, teacher: nn.Module) -> None:
    student_state = student.state_dict()
    teacher_state = teacher.state_dict()
    for name, student_value in student_state.items():
        teacher_value = teacher_state.get(name)
        if teacher_value is not None and tuple(teacher_value.shape) == tuple(student_value.shape):
            student_value.copy_(teacher_value.detach().to(device=student_value.device, dtype=student_value.dtype))
    student.load_state_dict(student_state, strict=True)


def initialize_projectors_from_channel_map(
    projector: ExpertLinearProjector,
    hidden_channels: torch.Tensor,
) -> None:
    with torch.no_grad():
        for linear in projector.projectors.values():
            linear.weight.zero_()
            linear.bias.zero_()
            for lite_idx, teacher_idx in enumerate(hidden_channels.tolist()):
                linear.weight[int(teacher_idx), int(lite_idx)] = 1.0


def initialize_lite_from_distilled(
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    projector: ExpertLinearProjector,
) -> Dict[str, Any]:
    """Initialize a narrower Lite model by selecting high-energy teacher channels."""
    d_teacher = int(teacher.hidden_dim)
    d_lite = int(student.hidden_dim)
    if d_lite > d_teacher:
        raise ValueError(f"Lite hidden dim {d_lite} cannot exceed teacher hidden dim {d_teacher}.")
    if list(student.gnn_expert_names) != list(teacher.gnn_expert_names):
        raise ValueError("Student and teacher expert paths differ; channel projection requires matching paths.")

    hidden_scores = compute_hidden_channel_scores(teacher)
    hidden_idx = _topk_indices(hidden_scores, d_lite)
    teacher_heads = int(next(iter(teacher.experts.values())).conv1.heads)
    lite_heads = int(next(iter(student.experts.values())).conv1.heads)
    if teacher_heads != lite_heads:
        raise ValueError("Student and teacher must use the same GAT head count.")
    teacher_head_idx = _expanded_head_indices(hidden_idx, d_teacher, teacher_heads)
    parameter_device = next(teacher.parameters()).device
    hidden_idx_device = hidden_idx.to(parameter_device)
    teacher_head_idx_device = teacher_head_idx.to(parameter_device)

    with torch.no_grad():
        _copy_exact_shape_parameters(student, teacher)
        for name in student.gnn_expert_names:
            lite_expert = student.experts[name]
            teacher_expert = teacher.experts[name]
            lite_expert.abstract_node_embeddings.weight.copy_(
                teacher_expert.abstract_node_embeddings.weight[:, hidden_idx_device]
            )
            lite_expert.align_norm.weight.copy_(teacher_expert.align_norm.weight[hidden_idx_device])
            lite_expert.align_norm.bias.copy_(teacher_expert.align_norm.bias[hidden_idx_device])
            for aligner_name, lite_aligner in lite_expert.aligners.items():
                teacher_aligner = teacher_expert.aligners[aligner_name]
                lite_aligner.weight.copy_(teacher_aligner.weight[hidden_idx_device, :])
                lite_aligner.bias.copy_(teacher_aligner.bias[hidden_idx_device])

            lite_expert.conv1.att_src.copy_(teacher_expert.conv1.att_src[:, :, hidden_idx_device])
            lite_expert.conv1.att_dst.copy_(teacher_expert.conv1.att_dst[:, :, hidden_idx_device])
            lite_expert.conv1.bias.copy_(teacher_expert.conv1.bias[teacher_head_idx_device])
            lite_expert.conv1.lin.weight.copy_(
                teacher_expert.conv1.lin.weight[teacher_head_idx_device][:, hidden_idx_device]
            )

            lite_expert.conv2.att_src.copy_(teacher_expert.conv2.att_src[:, :, hidden_idx_device])
            lite_expert.conv2.att_dst.copy_(teacher_expert.conv2.att_dst[:, :, hidden_idx_device])
            lite_expert.conv2.bias.copy_(teacher_expert.conv2.bias[hidden_idx_device])
            lite_expert.conv2.lin.weight.copy_(
                teacher_expert.conv2.lin.weight[hidden_idx_device][:, teacher_head_idx_device]
            )

        num_experts = int(student.num_total_experts)
        gate_hidden_idx = _topk_indices(
            teacher.gating_network[0].weight.detach().float().cpu().pow(2).sum(dim=1)
            + teacher.gating_network[2].weight.detach().float().cpu().pow(2).sum(dim=0),
            int(student.gating_network[0].out_features),
        )
        gate_input_idx = torch.cat([hidden_idx + path_idx * d_teacher for path_idx in range(num_experts)])
        gate_hidden_idx_device = gate_hidden_idx.to(parameter_device)
        gate_input_idx_device = gate_input_idx.to(parameter_device)
        student.gating_network[0].weight.copy_(teacher.gating_network[0].weight[gate_hidden_idx_device][:, gate_input_idx_device])
        student.gating_network[0].bias.copy_(teacher.gating_network[0].bias[gate_hidden_idx_device])
        student.gating_network[2].weight.copy_(teacher.gating_network[2].weight[:, gate_hidden_idx_device])
        student.gating_network[2].bias.copy_(teacher.gating_network[2].bias)

        agg_hidden_idx = _topk_indices(
            teacher.aggregator[1].weight.detach().float().cpu().pow(2).sum(dim=1)
            + teacher.aggregator[4].weight.detach().float().cpu().pow(2).sum(dim=0),
            int(student.aggregator[1].out_features),
        )
        agg_hidden_idx_device = agg_hidden_idx.to(parameter_device)
        student.aggregator[0].weight.copy_(teacher.aggregator[0].weight[hidden_idx_device])
        student.aggregator[0].bias.copy_(teacher.aggregator[0].bias[hidden_idx_device])
        student.aggregator[1].weight.copy_(teacher.aggregator[1].weight[agg_hidden_idx_device][:, hidden_idx_device])
        student.aggregator[1].bias.copy_(teacher.aggregator[1].bias[agg_hidden_idx_device])
        student.aggregator[4].weight.copy_(teacher.aggregator[4].weight[:, agg_hidden_idx_device])
        student.aggregator[4].bias.copy_(teacher.aggregator[4].bias)
        initialize_projectors_from_channel_map(projector, hidden_idx)

    return {
        "method": "distilled_channel_projection",
        "teacher_hidden_dim": d_teacher,
        "student_hidden_dim": d_lite,
        "selected_hidden_channels": [int(x) for x in hidden_idx.tolist()],
        "hidden_channel_scores": [float(x) for x in hidden_scores.tolist()],
        "selected_gate_hidden_channels": [int(x) for x in gate_hidden_idx.tolist()],
        "selected_aggregator_hidden_channels": [int(x) for x in agg_hidden_idx.tolist()],
    }


def embedding_kd_loss(
    student_embeddings: Dict[str, torch.Tensor],
    teacher_embeddings: Dict[str, torch.Tensor],
    projector: ExpertLinearProjector,
    normalize: bool,
) -> torch.Tensor:
    common = sorted(set(student_embeddings).intersection(teacher_embeddings).intersection(projector.projectors))
    if not common:
        sample = next(iter(student_embeddings.values()))
        return torch.zeros((), device=sample.device, dtype=sample.dtype)
    losses = []
    for name in common:
        student_z = projector.projectors[name](student_embeddings[name])
        teacher_z = teacher_embeddings[name].detach()
        if normalize:
            student_z = F.normalize(student_z, p=2, dim=1)
            teacher_z = F.normalize(teacher_z, p=2, dim=1)
        losses.append(F.mse_loss(student_z, teacher_z))
    return torch.stack(losses).mean()


def build_student(
    cfg: LiteJointKDConfig,
    train_ds,
    num_classes: int,
    d_lite: int,
    device: torch.device,
) -> HierarchicalMoE:
    vocab_path = str(Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml")
    return HierarchicalMoE(
        config_path=cfg.config_path,
        vocab_path=vocab_path,
        num_classes=num_classes,
        expert_graph_info=train_ds.expert_graphs,
        use_flow_features=False,
        num_flow_features=0,
        hidden_dim=int(d_lite),
        num_heads=cfg.num_heads,
        dropout_rate=cfg.dropout_rate,
        expert_gate_noise_std=0.0,
    ).to(device)


def unpack_logits_and_experts(model: HierarchicalMoE, batch: Dict[str, Any]):
    logits, _, experts = model(batch, return_expert_embeddings=True)
    return logits, experts


def flow_logits_and_labels(
    packet_logits: torch.Tensor,
    labels: torch.Tensor,
    flow_ids: torch.Tensor,
    num_classes: int,
):
    return aggregate_logits_by_flow_tensor(
        packet_logits=packet_logits,
        packet_labels=labels,
        flow_ids=flow_ids,
        num_classes=num_classes,
        method="mean_logits",
    )


@torch.no_grad()
def evaluate(model: HierarchicalMoE, dataloader, device: torch.device, num_classes: int, drop_fields: List[str]):
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    total_items = 0
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        batch = maybe_drop_fields_from_batch(batch, drop_field_names=drop_fields)
        any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
        labels = batch[any_key].y
        flow_ids = batch.get("flow_ids")
        logits, _ = model(batch)
        flow_logits, flow_labels, _ = flow_logits_and_labels(logits, labels, flow_ids, num_classes)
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
    metrics = calculate_metrics(cm)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics


def train_l1(
    cfg: LiteJointKDConfig,
    l1_mode: str,
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    train_loader,
    val_loader,
    num_classes: int,
    device: torch.device,
):
    if l1_mode == "none" or int(cfg.l1_epochs) <= 0:
        return {
            "mode": "none",
            "history": [],
            "best_epoch": None,
            "best_val_f1_macro": None,
        }
    for parameter in student.parameters():
        parameter.requires_grad = True
    if l1_mode == "head_only":
        for parameter in student.experts.parameters():
            parameter.requires_grad = False
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = optim.AdamW(trainable, lr=cfg.l1_lr, weight_decay=cfg.weight_decay)
    best_val = -1.0
    best_epoch = None
    best_state = None
    history = []
    for epoch in range(int(cfg.l1_epochs)):
        set_loader_epoch(train_loader, epoch)
        student.train()
        total_loss = 0.0
        total_items = 0
        for batch in tqdm(train_loader, desc=f"[LiteJointKD-L1] {epoch + 1}/{cfg.l1_epochs}", leave=False):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=list(cfg.drop_field_names))
            any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids")
            logits_s, _ = student(batch)
            flow_s, flow_labels, _ = flow_logits_and_labels(logits_s, labels, flow_ids, num_classes)
            if flow_s.size(0) == 0:
                continue
            ce = F.cross_entropy(flow_s, flow_labels)
            loss = ce
            if cfg.l1_use_logits_kd:
                with torch.no_grad():
                    logits_t, _ = teacher(batch)
                flow_t, _, _ = flow_logits_and_labels(logits_t, labels, flow_ids, num_classes)
                kd = kd_kl(flow_s, flow_t.detach(), cfg.kd_temperature)
                loss = (1.0 - float(cfg.l1_kd_alpha)) * ce + float(cfg.l1_kd_alpha) * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * int(flow_labels.size(0))
            total_items += int(flow_labels.size(0))
        record = {"epoch": int(epoch + 1), "train_loss": total_loss / max(1, total_items)}
        if val_loader is not None:
            val_metrics = evaluate(student, val_loader, device, num_classes, list(cfg.drop_field_names))
            record["val_f1_macro"] = maybe_float(val_metrics.get("f1_macro"))
            if float(val_metrics.get("f1_macro", 0.0)) > best_val:
                best_val = float(val_metrics["f1_macro"])
                best_epoch = int(epoch + 1)
                best_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
        history.append(record)
    if best_state is not None:
        student.load_state_dict(best_state, strict=True)
    return {
        "mode": str(l1_mode),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val if best_val >= 0 else None,
    }


def train_l2(
    cfg: LiteJointKDConfig,
    student: HierarchicalMoE,
    teacher: HierarchicalMoE,
    projector: ExpertLinearProjector,
    train_loader,
    val_loader,
    num_classes: int,
    device: torch.device,
    lambda_emb: float,
    normalize_embeddings: bool,
    sampler_epoch_offset: int,
):
    for parameter in student.parameters():
        parameter.requires_grad = True
    optimizer = optim.AdamW(
        list(student.parameters()) + list(projector.parameters()),
        lr=cfg.l2_lr,
        weight_decay=cfg.weight_decay,
    )
    best_val = -1.0
    best_epoch = None
    best_student_state = None
    best_projector_state = None
    history = []
    for epoch in range(int(cfg.l2_epochs)):
        set_loader_epoch(train_loader, int(sampler_epoch_offset) + epoch)
        student.train()
        projector.train()
        total_loss = 0.0
        total_ce = 0.0
        total_kd = 0.0
        total_emb = 0.0
        total_items = 0
        for batch in tqdm(train_loader, desc=f"[LiteJointKD-L2 emb={lambda_emb:g}] {epoch + 1}/{cfg.l2_epochs}", leave=False):
            batch = move_batch_to_device(batch, device)
            batch = maybe_drop_fields_from_batch(batch, drop_field_names=list(cfg.drop_field_names))
            any_key = next(k for k, value in batch.items() if hasattr(value, "y"))
            labels = batch[any_key].y
            flow_ids = batch.get("flow_ids")
            if float(lambda_emb) > 0.0:
                logits_s, expert_s = unpack_logits_and_experts(student, batch)
                with torch.no_grad():
                    logits_t, expert_t = unpack_logits_and_experts(teacher, batch)
            else:
                logits_s, _ = student(batch)
                with torch.no_grad():
                    logits_t, _ = teacher(batch)
            flow_s, flow_labels, _ = flow_logits_and_labels(logits_s, labels, flow_ids, num_classes)
            flow_t, _, _ = flow_logits_and_labels(logits_t, labels, flow_ids, num_classes)
            if flow_s.size(0) == 0:
                continue
            ce = F.cross_entropy(flow_s, flow_labels)
            kd = kd_kl(flow_s, flow_t.detach(), cfg.kd_temperature)
            emb = (
                embedding_kd_loss(expert_s, expert_t, projector, normalize=normalize_embeddings)
                if float(lambda_emb) > 0.0
                else torch.zeros((), device=ce.device, dtype=ce.dtype)
            )
            loss = (1.0 - float(cfg.kd_alpha)) * ce + float(cfg.kd_alpha) * kd + float(lambda_emb) * emb
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(projector.parameters()),
                max_norm=1.0,
            )
            optimizer.step()
            items = int(flow_labels.size(0))
            total_loss += float(loss.item()) * items
            total_ce += float(ce.item()) * items
            total_kd += float(kd.item()) * items
            total_emb += float(emb.item()) * items
            total_items += items
        record = {
            "epoch": int(epoch + 1),
            "train_loss": total_loss / max(1, total_items),
            "ce_loss": total_ce / max(1, total_items),
            "logits_kd_loss": total_kd / max(1, total_items),
            "embedding_kd_loss": total_emb / max(1, total_items),
        }
        if val_loader is not None:
            val_metrics = evaluate(student, val_loader, device, num_classes, list(cfg.drop_field_names))
            record["val_f1_macro"] = maybe_float(val_metrics.get("f1_macro"))
            if float(val_metrics.get("f1_macro", 0.0)) > best_val:
                best_val = float(val_metrics["f1_macro"])
                best_epoch = int(epoch + 1)
                best_student_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
                best_projector_state = {key: value.detach().cpu().clone() for key, value in projector.state_dict().items()}
        history.append(record)
    if best_student_state is not None:
        student.load_state_dict(best_student_state, strict=True)
    if best_projector_state is not None:
        projector.load_state_dict(best_projector_state, strict=True)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val if best_val >= 0 else None,
    }


def train_one(
    cfg: LiteJointKDConfig,
    sweep_names: List[str],
    d_lite: int,
    student_init_mode: str,
    lambda_emb: float,
    l1_mode: str,
    normalize_embeddings: bool,
    teacher: HierarchicalMoE,
    train_ds,
    train_loader,
    val_loader,
    test_loader,
    num_classes: int,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    set_seed(cfg.seed, deterministic=True)
    student = build_student(cfg, train_ds, num_classes, d_lite, device)
    projector = ExpertLinearProjector(list(student.gnn_expert_names), d_lite, cfg.distilled_hidden_dim).to(device)
    projection_metadata: Dict[str, Any] = {"method": "random"}
    if student_init_mode == "distilled_channel_projection":
        projection_metadata = initialize_lite_from_distilled(student, teacher, projector)

    l1 = train_l1(cfg, l1_mode, student, teacher, train_loader, val_loader, num_classes, device)
    norm_tag = "norm" if normalize_embeddings else "raw"
    init_tag = "proj" if student_init_mode == "distilled_channel_projection" else "random"
    tag = f"d{int(d_lite)}_init{init_tag}_l1{l1_mode}_emb{str(float(lambda_emb)).replace('.', 'p')}_{norm_tag}"
    projection_metadata_path = out_dir / f"lite_joint_kd_{tag}_projection_metadata.json"
    projection_metadata_path.write_text(
        json.dumps(to_jsonable(projection_metadata), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    l1_path = out_dir / f"lite_joint_kd_{tag}_l1.pth"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "stage": "l1",
            "d_lite": int(d_lite),
            "student_init_mode": str(student_init_mode),
            "projection_metadata": projection_metadata,
            "config": asdict(cfg),
        },
        l1_path,
    )

    l2 = train_l2(
        cfg,
        student,
        teacher,
        projector,
        train_loader,
        val_loader,
        num_classes,
        device,
        lambda_emb,
        normalize_embeddings,
        0 if l1_mode == "none" else int(cfg.l1_epochs),
    )
    test_metrics = evaluate(student, test_loader, device, num_classes, list(cfg.drop_field_names))
    deploy_params = int(sum(parameter.numel() for parameter in student.parameters()))
    projector_params = int(sum(parameter.numel() for parameter in projector.parameters()))
    packets_per_batch = (
        int(cfg.flow_micro_packets_per_flow * cfg.flow_macro_flows_per_batch)
        if cfg.enable_flow_centric_batching
        else int(cfg.batch_size)
    )
    flops = estimate_hierarchical_moe_flops(
        expert_graphs=train_ds.expert_graphs,
        hidden_dim=int(d_lite),
        num_heads=cfg.num_heads,
        packets_per_batch=packets_per_batch,
        train_multiplier=3.0,
    )
    forward_flops = maybe_float(flops.get("forward_flops_per_batch"))
    f1_macro = maybe_float(test_metrics.get("f1_macro"))

    train_path = out_dir / f"lite_joint_kd_{tag}_train.pth"
    deploy_path = out_dir / f"lite_joint_kd_{tag}_deploy.pth"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "projector_state_dict": projector.state_dict(),
            "stage": "l2",
            "d_lite": int(d_lite),
            "student_init_mode": str(student_init_mode),
            "projection_metadata": projection_metadata,
            "lambda_emb": float(lambda_emb),
            "normalize_embeddings": bool(normalize_embeddings),
            "num_classes": int(num_classes),
            "config": asdict(cfg),
            "l1": l1,
            "l2": l2,
            "test_metrics": test_metrics,
        },
        train_path,
    )
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "stage": "deploy",
            "d_lite": int(d_lite),
            "student_init_mode": str(student_init_mode),
            "num_classes": int(num_classes),
            "test_metrics": test_metrics,
        },
        deploy_path,
    )
    result = {
        "exp_name": "lite_joint_embedding_logits_kd",
        "sweep_names": "|".join(sweep_names),
        "d_lite": int(d_lite),
        "student_init_mode": str(student_init_mode),
        "lambda_emb": float(lambda_emb),
        "normalize_embeddings": bool(normalize_embeddings),
        "l1_mode": str(l1_mode),
        "l1_loss": "ce_logits_kd" if cfg.l1_use_logits_kd else "ce",
        "l1_best_epoch": l1.get("best_epoch"),
        "l1_best_val_f1_macro": l1.get("best_val_f1_macro"),
        "l2_best_epoch": l2.get("best_epoch"),
        "best_val_f1_macro": l2.get("best_val_f1_macro"),
        "test_accuracy": maybe_float(test_metrics.get("accuracy")),
        "test_f1_macro": f1_macro,
        "test_loss": maybe_float(test_metrics.get("loss")),
        "deploy_params_total": deploy_params,
        "projector_params_train_only": projector_params if float(lambda_emb) > 0.0 else 0,
        "projector_params_allocated": projector_params,
        "train_params_total": int(deploy_params + (projector_params if float(lambda_emb) > 0.0 else 0)),
        "deploy_forward_flops_per_batch": forward_flops,
        "f1_per_million_params": safe_div(f1_macro, safe_div(float(deploy_params), 1e6)),
        "f1_per_gflop": safe_div(f1_macro, safe_div(forward_flops, 1e9) if forward_flops else None),
        "l1_ckpt_path": str(l1_path),
        "train_ckpt_path": str(train_path),
        "deploy_ckpt_path": str(deploy_path),
        "projection_metadata_path": str(projection_metadata_path),
    }
    report_path = out_dir / f"lite_joint_kd_{tag}_report.json"
    report_path.write_text(
        json.dumps(to_jsonable({"result": result, "l1": l1, "l2": l2}), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    result["report_path"] = str(report_path)
    del student
    del projector
    release_memory()
    return result


def resolve_artifacts(cfg: LiteJointKDConfig):
    run_dir = Path(cfg.run_dir)
    if cfg.distilled_ckpt_path:
        distilled_ckpt = Path(cfg.distilled_ckpt_path)
    else:
        distilled_ckpt = run_dir / "phase3_distilled" / "phase3_distilled" / "best_stage_b_val_f1.pth"
        if not distilled_ckpt.exists():
            summary = json.loads((run_dir / "summary_all.json").read_text(encoding="utf-8"))
            distilled_ckpt = Path(summary["artifacts"]["phase3_distilled_ckpt"])
    if cfg.ptgd_spec_path:
        ptgd_spec = Path(cfg.ptgd_spec_path)
    else:
        specs = sorted((run_dir / "phase2_ptgd_spec").glob("*_ptgd_topk*_plusk_noroot_sink.json"))
        if not specs:
            raise FileNotFoundError(f"No PTG-d spec under: {run_dir / 'phase2_ptgd_spec'}")
        ptgd_spec = specs[0]
    if not distilled_ckpt.exists():
        raise FileNotFoundError(f"Distilled checkpoint not found: {distilled_ckpt}")
    if not ptgd_spec.exists():
        raise FileNotFoundError(f"PTG-d spec not found: {ptgd_spec}")
    return run_dir, distilled_ckpt, ptgd_spec


def main() -> None:
    cfg = build_cfg(USER_SETTINGS)
    set_seed(cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir, distilled_ckpt, ptgd_spec = resolve_artifacts(cfg)
    out_dir = run_dir / "phase4_lite_joint_kd"
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_cfg = make_base_cfg(cfg, hidden_dim=cfg.distilled_hidden_dim)
    train_ds, train_loader, val_loader, test_loader, num_classes = build_distilled_dataloaders(
        teacher_cfg,
        str(ptgd_spec),
    )
    teacher = load_distilled_teacher_model(teacher_cfg, train_ds, num_classes, device, distilled_ckpt)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    rows: List[Dict[str, Any]] = []
    trials = build_sweep_trials(cfg)
    print(f"[config] targeted sweep trials: {len(trials)}")
    for trial in trials:
        rows.append(
            train_one(
                cfg=cfg,
                sweep_names=list(trial["sweep_names"]),
                d_lite=int(trial["d_lite"]),
                student_init_mode=str(trial["student_init_mode"]),
                lambda_emb=float(trial["lambda_emb"]),
                l1_mode=str(trial["l1_mode"]),
                normalize_embeddings=bool(trial["normalize_embeddings"]),
                teacher=teacher,
                train_ds=train_ds,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                num_classes=num_classes,
                device=device,
                out_dir=out_dir,
            )
        )

    summary = pd.DataFrame(rows).sort_values("test_f1_macro", ascending=False)
    summary_path = out_dir / "lite_joint_kd_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    lambda_summary_path = out_dir / "lambda_emb_sweep_summary.csv"
    width_summary_path = out_dir / "width_sweep_summary.csv"
    grid_summary_path = out_dir / "width_lambda_grid_sweep_summary.csv"
    stress_summary_path = out_dir / "lambda_stress_sweep_summary.csv"
    lambda_summary = summary[summary["sweep_names"].str.contains("lambda_emb_sweep", regex=False)].copy()
    width_summary = summary[summary["sweep_names"].str.contains("width_sweep", regex=False)].copy()
    grid_summary = summary[summary["sweep_names"].str.contains("width_lambda_grid_sweep", regex=False)].copy()
    stress_summary = summary[summary["sweep_names"].str.contains("lambda_stress_sweep", regex=False)].copy()
    lambda_summary.sort_values("lambda_emb").to_csv(lambda_summary_path, index=False, encoding="utf-8-sig")
    width_summary.sort_values("d_lite").to_csv(width_summary_path, index=False, encoding="utf-8-sig")
    grid_summary.sort_values(["d_lite", "lambda_emb"]).to_csv(grid_summary_path, index=False, encoding="utf-8-sig")
    stress_summary.sort_values("lambda_emb").to_csv(stress_summary_path, index=False, encoding="utf-8-sig")
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "distilled_ckpt": str(distilled_ckpt),
        "ptgd_spec": str(ptgd_spec),
        "summary_csv": str(summary_path),
        "lambda_emb_sweep_summary_csv": str(lambda_summary_path),
        "width_sweep_summary_csv": str(width_summary_path),
        "width_lambda_grid_sweep_summary_csv": str(grid_summary_path),
        "lambda_stress_sweep_summary_csv": str(stress_summary_path),
        "rows": rows,
    }
    (out_dir / "lite_joint_kd_report.json").write_text(
        json.dumps(to_jsonable(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[done] summary: {summary_path}")


if __name__ == "__main__":
    main()
