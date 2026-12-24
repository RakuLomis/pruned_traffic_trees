from __future__ import annotations

from typing import Optional

import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from models.ProtocolTreeGAttention_le import HierarchicalMoE
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from utils.pyg_batch_utils import concat_ssl_views


class _FakeExpert(nn.Module):
    def __init__(self, name: str, calls: dict[str, int]):
        super().__init__()
        self.name = name
        self.calls = calls
        self.node_fields = [f"{name}_field"]

    def forward(self, data: Data):
        self.calls[self.name] += int(data.expert_values.size(0))
        return data.expert_values, torch.ones(1, device=data.expert_values.device)


class _CaptureGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("anchor", nn.Parameter(torch.zeros(())))
        self.latest_input: Optional[torch.Tensor] = None

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        self.latest_input = values.detach().clone()
        return torch.zeros(values.size(0), 2, device=values.device) + self.anchor


@pytest.fixture
def toy_model(monkeypatch):
    calls = {"ip": 0, "tls": 0}

    def fake_base_init(self, *args, **kwargs):
        nn.Module.__init__(self)
        self.use_flow_features = False
        self.hidden_dim = 2
        self.expert_gate_noise_std = 0.0
        self.experts = nn.ModuleDict(
            {name: _FakeExpert(name, calls) for name in ("ip", "tls")}
        )
        self.gnn_expert_names = ["ip", "tls"]
        self.num_gnn_experts = 2
        self.num_total_experts = 2
        self.gating_network = _CaptureGate()
        self.aggregator = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.aggregator.weight.copy_(torch.eye(2))
        self._latest_expert_weights = None

    monkeypatch.setattr(HierarchicalMoE, "__init__", fake_base_init)

    def build(
        *,
        mask: bool = True,
        skip: bool = True,
        always_keep: Optional[list[str]] = None,
        legacy: bool = False,
        sparse_mask_mode: str = "presence_mask",
    ):
        calls.update(ip=0, tls=0)
        sparse_kwargs = dict(
            sparse_mask_mode=sparse_mask_mode,
            sparse_dispatch_mode="grouped",
            always_keep_experts=always_keep,
        )
        if not legacy:
            sparse_kwargs.update(
                presence_mask_enabled=mask,
                actual_skip_enabled=skip,
            )
        model = SparseHierarchicalMoE(
            config_path="unused",
            vocab_path="unused",
            num_classes=2,
            expert_graph_info={},
            **sparse_kwargs,
        )
        model.eval()
        return model, calls

    return build


def _expert_data(values: list[list[float]]) -> Data:
    batch_size = len(values)
    return Data(
        expert_values=torch.tensor(values, dtype=torch.float32),
        y=torch.zeros(batch_size, dtype=torch.long),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        batch=torch.arange(batch_size, dtype=torch.long),
        num_nodes=batch_size,
    )


def make_batch(mask):
    batch = {
        "ip": _expert_data([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "tls": _expert_data([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
        "expert_presence_names": ["ip", "tls"],
    }
    if mask is not None:
        batch["expert_presence_mask"] = torch.tensor(mask, dtype=torch.float32)
    return batch


def test_presence_mask_without_skip_executes_all_and_zeros_before_gate(toy_model):
    model, calls = toy_model(mask=True, skip=False)
    batch = make_batch(mask=[[1, 0], [1, 1], [0, 1]])
    logits, _, experts = model(batch, return_expert_embeddings=True)

    assert calls == {"ip": 3, "tls": 3}
    assert model.get_sparse_stats()["executed_sample_count_by_expert"] == {
        "ip": 3,
        "tls": 3,
    }
    assert torch.isfinite(logits).all()
    assert experts["ip"][2].eq(0).all()
    assert experts["tls"][0].eq(0).all()
    assert model.gating_network.latest_input[2, :2].eq(0).all()
    assert model.gating_network.latest_input[0, 2:].eq(0).all()


def test_dense_mask_and_grouped_skip_are_semantically_equivalent(toy_model):
    dense, _ = toy_model(mask=True, skip=False)
    sparse, _ = toy_model(mask=True, skip=True)
    sparse.load_state_dict(dense.state_dict())
    batch = make_batch(mask=[[1, 0], [1, 1], [0, 1]])

    assert torch.allclose(dense(batch)[0], sparse(batch)[0], atol=1e-6, rtol=0)


def test_precompacted_grouped_expert_matches_runtime_compaction(toy_model):
    reference, _ = toy_model(mask=True, skip=True)
    compact, _ = toy_model(mask=True, skip=True)
    compact.load_state_dict(reference.state_dict())
    mask = [[1, 0], [1, 1], [0, 1]]
    reference_batch = make_batch(mask=mask)
    compact_batch = make_batch(mask=mask)
    compact_tls = _expert_data([[30.0, 40.0], [50.0, 60.0]])
    compact_tls.original_graph_indices = torch.tensor([1, 2], dtype=torch.long)
    compact_tls.original_graph_count = 3
    compact_batch["tls"] = compact_tls

    reference_logits, _, reference_experts = reference(
        reference_batch,
        return_expert_embeddings=True,
    )
    compact_logits, _, compact_experts = compact(
        compact_batch,
        return_expert_embeddings=True,
    )
    assert torch.equal(compact_logits, reference_logits)
    assert torch.equal(compact_experts["tls"], reference_experts["tls"])


def test_compact_concat_single_forward_matches_two_serial_eval_forwards(toy_model):
    serial, _ = toy_model(mask=True, skip=True)
    packed_model, _ = toy_model(mask=True, skip=True)
    packed_model.load_state_dict(serial.state_dict())
    presence = [[1, 0], [1, 1], [0, 1]]

    def make_view(ip_values, tls_values):
        batch = {
            "ip": _expert_data(ip_values),
            "tls": _expert_data(tls_values),
            "flow_ids": torch.tensor([10, 10, 20]),
            "packet_positions": torch.tensor([0, 1, 0]),
            "expert_presence_mask": torch.tensor(presence, dtype=torch.float32),
            "expert_presence_names": ["ip", "tls"],
        }
        compact_tls = _expert_data([tls_values[1], tls_values[2]])
        compact_tls.original_graph_indices = torch.tensor([1, 2], dtype=torch.long)
        compact_tls.original_graph_count = 3
        batch["tls"] = compact_tls
        return batch

    left = make_view(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
    )
    right = make_view(
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        [[70.0, 80.0], [90.0, 100.0], [110.0, 120.0]],
    )
    left_logits, _, left_packet, left_experts = serial(
        left, return_packet_repr=True, return_expert_embeddings=True
    )
    right_logits, _, right_packet, right_experts = serial(
        right, return_packet_repr=True, return_expert_embeddings=True
    )

    packed, split_at = concat_ssl_views(
        left,
        right,
        {
            "ip": {"num_nodes_per_graph": 1, "sink_idx": 0},
            "tls": {"num_nodes_per_graph": 1, "sink_idx": 0},
        },
    )
    packed_logits, _, packed_packet, packed_experts = packed_model(
        packed, return_packet_repr=True, return_expert_embeddings=True
    )

    assert split_at == 3
    assert torch.equal(packed_logits[:split_at], left_logits)
    assert torch.equal(packed_logits[split_at:], right_logits)
    assert torch.equal(packed_packet[:split_at], left_packet)
    assert torch.equal(packed_packet[split_at:], right_packet)
    for name in ("ip", "tls"):
        assert torch.equal(packed_experts[name][:split_at], left_experts[name])
        assert torch.equal(packed_experts[name][split_at:], right_experts[name])


def test_actual_skip_reduces_executed_samples(toy_model):
    model, calls = toy_model(mask=True, skip=True)
    model(make_batch(mask=[[1, 0], [1, 1], [0, 1]]))

    stats = model.get_sparse_stats()
    assert calls == {"ip": 2, "tls": 2}
    assert stats["executed_sample_count_by_expert"] == {"ip": 2, "tls": 2}
    assert stats["skipped_sample_count_by_expert"] == {"ip": 1, "tls": 1}
    assert stats["actual_skip_enabled"] is True
    assert stats["presence_mask_enabled"] is True


def test_always_on_expert_executes_every_sample(toy_model):
    model, calls = toy_model(mask=True, skip=True, always_keep=["ip"])
    _, _, experts = model(
        make_batch(mask=[[0, 0], [0, 1], [0, 0]]),
        return_expert_embeddings=True,
    )

    assert calls == {"ip": 3, "tls": 1}
    assert model.get_sparse_stats()["executed_sample_count_by_expert"]["ip"] == 3
    assert experts["ip"].ne(0).any(dim=1).all()


def test_explicit_presence_mode_requires_mask(toy_model):
    model, _ = toy_model(mask=True, skip=False)

    with pytest.raises(ValueError, match="requires expert_presence_mask"):
        model(make_batch(mask=None))


def test_legacy_presence_mask_mode_allows_missing_mask(toy_model):
    model, calls = toy_model(legacy=True)

    logits, _ = model(make_batch(mask=None))

    assert calls == {"ip": 3, "tls": 3}
    assert torch.isfinite(logits).all()
    assert model.presence_mask_enabled is True
    assert model.actual_skip_enabled is True


def test_legacy_grouped_batch_skip_only_masks_weights_at_expert_level(toy_model):
    model, _ = toy_model(legacy=True, sparse_mask_mode="batch_skip_only")

    model(make_batch(mask=[[1, 0], [1, 1], [0, 1]]))

    assert model.get_sparse_stats()["executed_sample_count_by_expert"] == {
        "ip": 2,
        "tls": 2,
    }
    assert torch.equal(model._latest_expert_weights, torch.full((3, 2), 0.5))


def test_optional_moe_details_preserve_default_output_and_expose_live_weights(toy_model):
    model, _ = toy_model(mask=True, skip=False)
    batch = make_batch(mask=[[1, 0], [1, 1], [0, 1]])

    default_output = model(batch)
    logits, _, details = model(batch, return_moe_details=True)

    assert len(default_output) == 2
    assert torch.equal(logits, default_output[0])
    assert details["expert_names"] == ["ip", "tls"]
    assert details["expert_weights"].requires_grad
    assert details["weighted_contributions"].shape == (3, 2, 2)
    assert torch.equal(
        details["total_sparse_mask"],
        torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    )
