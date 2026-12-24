from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data

from models.ProtocolTreeGAttention_le import PTGAMiniExpert
from utils.ssl_augment import apply_node_feature_mask


class StubFieldEmbedder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding_slices = {"tcp.len": (0, 1)}

    def forward(self, values):
        return {"tcp.len": values["tcp.len"].float().view(-1, 1)}


def _data(values=(0.0, 3.0)) -> Data:
    batch_size = len(values)
    return Data(
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long),
        batch=torch.tensor([0, 0, 1, 1], dtype=torch.long),
        y=torch.tensor([0, 1], dtype=torch.long),
        num_nodes=batch_size * 2,
        root=torch.zeros(batch_size, dtype=torch.long),
        **{"tcp.len": torch.tensor(values, dtype=torch.float32)},
    )


def test_explicit_mask_keeps_raw_value_and_records_only_physical_nodes():
    original = _data()
    augmented, info = apply_node_feature_mask(
        {"tcp_core": original},
        mask_ratio=1.0,
        mask_semantics="explicit_token",
    )
    data = augmented["tcp_core"]

    assert torch.equal(data["tcp.len"], original["tcp.len"])
    assert data.ssl_field_mask_names == ["tcp.len"]
    assert data.ssl_field_mask.dtype == torch.bool
    assert data.ssl_field_mask.tolist() == [[True], [True]]
    assert info["tcp_core"] == ["tcp.len"]


def test_explicit_mask_token_receives_gradient():
    augmented, _ = apply_node_feature_mask(
        {"tcp_core": _data()},
        mask_ratio=1.0,
        mask_semantics="explicit_token",
    )
    expert = PTGAMiniExpert(
        field_embedder=StubFieldEmbedder(),
        node_fields_list=["root", "tcp.len"],
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        hidden_dim=4,
        num_heads=1,
        dropout_rate=0.0,
        ssl_mask_semantics="explicit_token",
    )
    output, _ = expert(augmented["tcp_core"])
    output.sum().backward()

    assert expert.ssl_mask_token.grad is not None
    assert torch.count_nonzero(expert.ssl_mask_token.grad).item() > 0


def test_no_mask_forward_is_unchanged_by_explicit_token_capability():
    torch.manual_seed(11)
    legacy = PTGAMiniExpert(
        field_embedder=StubFieldEmbedder(),
        node_fields_list=["root", "tcp.len"],
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        hidden_dim=4,
        num_heads=1,
        dropout_rate=0.0,
        ssl_mask_semantics="zero_legacy",
    )
    torch.manual_seed(11)
    explicit = PTGAMiniExpert(
        field_embedder=StubFieldEmbedder(),
        node_fields_list=["root", "tcp.len"],
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        hidden_dim=4,
        num_heads=1,
        dropout_rate=0.0,
        ssl_mask_semantics="explicit_token",
    )
    explicit.load_state_dict(legacy.state_dict(), strict=False)
    legacy.eval()
    explicit.eval()

    legacy_out, _ = legacy(_data())
    explicit_out, _ = explicit(_data())
    assert torch.allclose(legacy_out, explicit_out, atol=0.0, rtol=0.0)
