from __future__ import annotations

import pytest
import torch

from utils.model_utils import (
    effective_flops_from_execution_counts,
    estimate_sparse_moe_flops,
)


def test_effective_flops_weights_each_expert_cost():
    report = {
        "always_on_flops_per_batch": 100.0,
        "expert_flops_per_sample": {"cheap": 10.0, "expensive": 100.0},
    }
    counts = {"cheap": 4, "expensive": 1}
    assert effective_flops_from_execution_counts(report, counts) == 240.0


def test_dense_execution_uses_batch_size_for_every_expert():
    report = {
        "always_on_flops_per_batch": 100.0,
        "expert_flops_per_sample": {"cheap": 10.0, "expensive": 100.0},
    }
    assert effective_flops_from_execution_counts(
        report, {"cheap": 4, "expensive": 4}
    ) == 540.0


def test_effective_flops_requires_a_count_for_every_expert():
    report = {
        "always_on_flops_per_batch": 100.0,
        "expert_flops_per_sample": {"cheap": 10.0, "expensive": 100.0},
    }

    with pytest.raises(
        KeyError, match=r"Missing execution counts for experts: \['expensive'\]"
    ):
        effective_flops_from_execution_counts(report, {"cheap": 4})


def test_effective_flops_scales_always_on_cost_by_actual_packet_count():
    report = {
        "always_on_flops_per_sample": 25.0,
        "always_on_flops_per_batch": 100.0,
        "expert_flops_per_sample": {"cheap": 10.0, "expensive": 100.0},
    }

    assert effective_flops_from_execution_counts(
        report, {"cheap": 2, "expensive": 2}, packet_count=2
    ) == 270.0
    assert effective_flops_from_execution_counts(
        report, {"cheap": 4, "expensive": 1}, packet_count=4
    ) == 240.0


def test_effective_flops_rejects_nonpositive_packet_count():
    report = {
        "always_on_flops_per_sample": 25.0,
        "always_on_flops_per_batch": 100.0,
        "expert_flops_per_sample": {"cheap": 10.0},
    }

    with pytest.raises(ValueError, match="packet_count"):
        effective_flops_from_execution_counts(report, {"cheap": 1}, packet_count=0)


def test_flops_estimator_rejects_nonpositive_nominal_packet_count():
    with pytest.raises(ValueError, match="packets_per_batch"):
        estimate_sparse_moe_flops({}, 8, 2, 3, 0, 0)


def test_sparse_moe_flops_preserves_expert_breakdown_and_dense_total():
    toy_graphs = {
        "cheap": {
            "all_nodes": ["a", "b"],
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        },
        "expensive": {
            "all_nodes": ["a", "b", "c"],
            "edge_index": torch.tensor(
                [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
            ),
        },
    }

    report = estimate_sparse_moe_flops(
        expert_graphs=toy_graphs,
        hidden_dim=8,
        num_heads=2,
        num_classes=3,
        packets_per_batch=4,
        num_total_experts=2,
    )

    expected = report["always_on_flops_per_batch"] + 4 * sum(
        report["expert_flops_per_sample"].values()
    )
    assert report["dense_flops_per_batch"] == expected
    assert report["always_on_flops_per_batch"] == 1120
    assert report["dense_flops_per_batch"] == 7968
    assert report["train_multiplier_assumed"] == 3.0
    assert report["dense_train_flops_per_batch"] == 23904
    assert report["experts"] == {
        "cheap": {"nodes": 2, "edges": 2, "forward_flops_per_packet": 656},
        "expensive": {
            "nodes": 3,
            "edges": 4,
            "forward_flops_per_packet": 1056,
        },
    }
