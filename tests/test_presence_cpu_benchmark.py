from dataclasses import FrozenInstanceError

import pytest
import torch

import cpu_sparse_moe_benchmark as benchmark_module

from cpu_sparse_moe_benchmark import (
    BenchmarkRuntimeConfig,
    benchmark_condition,
    collect_cpu_runtime_metadata,
    summarize_benchmark_samples,
)


def test_summarize_benchmark_samples_uses_real_counts():
    result = summarize_benchmark_samples(
        latency_ms=[10.0, 20.0],
        packet_counts=[64, 64],
        flow_counts=[8, 8],
    )

    assert result["latency_ms"]["p50"] == 15.0
    assert result["throughput"]["flows_per_sec"] == pytest.approx(16 / 0.03)


def test_runtime_metadata_has_fixed_thread_fields():
    metadata = collect_cpu_runtime_metadata()

    assert {"cpu_model", "pytorch_version", "num_threads", "num_interop_threads"} <= set(metadata)


def test_benchmark_runtime_config_is_frozen():
    runtime = BenchmarkRuntimeConfig()

    with pytest.raises(FrozenInstanceError):
        runtime.bench_steps = 2


class _NodeBatch:
    def __init__(self, packet_count):
        self.y = torch.zeros(packet_count, dtype=torch.long)


class _SparseModel(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.forward_index = 0

    def forward(self, batch):
        self.events.append("forward")
        self.forward_index += 1
        packet_count = int(batch["node"].y.size(0))
        return torch.zeros((packet_count, 2)), None

    def get_sparse_stats(self):
        return {
            "executed_sample_count_by_expert": {
                "ip": self.forward_index,
                "tls": 2 * self.forward_index,
            }
        }


def test_benchmark_condition_records_per_batch_sparse_counts_and_exact_timing_boundary(monkeypatch):
    events = []
    batches = [
        {"node": _NodeBatch(3), "flow_ids": torch.tensor([0, 0, 1])},
        {"node": _NodeBatch(4), "flow_ids": torch.tensor([0, 0, 1, 1])},
        {"node": _NodeBatch(5), "flow_ids": torch.tensor([0, 0, 1, 1, 2])},
    ]

    def fake_move(batch, device):
        events.append("move")
        return batch

    def fake_drop(batch, drop_field_names):
        events.append("drop")
        return batch

    def fake_aggregate(packet_logits, packet_labels, flow_ids, num_classes, method):
        events.append("aggregate")
        flow_count = int(torch.unique(flow_ids).numel())
        return torch.zeros((flow_count, num_classes)), torch.zeros(flow_count, dtype=torch.long), None

    clock = iter([1.00, 1.01, 2.00, 2.02, 3.00, 3.03])

    def fake_perf_counter():
        events.append("clock")
        return next(clock)

    monkeypatch.setattr(benchmark_module, "move_batch_to_device", fake_move)
    monkeypatch.setattr(benchmark_module, "maybe_drop_fields_from_batch", fake_drop)
    monkeypatch.setattr(benchmark_module, "aggregate_logits_by_flow_tensor", fake_aggregate)
    monkeypatch.setattr(benchmark_module.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(benchmark_module, "psutil", None)

    result = benchmark_condition(
        model=_SparseModel(events),
        dataloader=batches,
        num_classes=2,
        drop_fields=["tls.sni"],
        runtime=BenchmarkRuntimeConfig(warmup_steps=1, bench_steps=2),
        condition_id="D3",
        seed=42,
        repeat_id=4,
        checkpoint_sha256="abc123",
    )

    assert result["condition_id"] == "D3"
    assert result["seed"] == 42
    assert result["repeat_id"] == 4
    assert result["checkpoint_sha256"] == "abc123"
    assert result["raw"] == {
        "latency_ms": pytest.approx([20.0, 30.0]),
        "packet_counts": [4, 5],
        "flow_counts": [2, 3],
        "executed_sample_count_by_expert": [
            {"ip": 2, "tls": 4},
            {"ip": 3, "tls": 6},
        ],
    }
    assert result["sparse_stats"]["executed_sample_count_by_expert"] == {"ip": 5, "tls": 10}
    assert events == ["move", "drop", "clock", "forward", "aggregate", "clock"] * 3


def test_benchmark_model_delegates_and_preserves_legacy_output(monkeypatch):
    full_result = {
        "latency_ms": {"p50": 1.0},
        "throughput": {"flows_per_sec": 2.0},
        "timing_samples": 3,
        "memory_rss": {"before_mb": 4.0},
        "raw": {"latency_ms": [1.0]},
        "runtime_metadata": {"cpu_model": "test"},
    }
    calls = []

    def fake_benchmark_condition(**kwargs):
        calls.append(kwargs)
        return full_result

    monkeypatch.setattr(benchmark_module, "benchmark_condition", fake_benchmark_condition)

    result = benchmark_module.benchmark_model(
        model="model",
        dataloader="loader",
        num_classes=7,
        drop_fields=["tls.sni"],
        warmup_steps=2,
        bench_steps=5,
        tag="legacy",
    )

    assert set(result) == {"latency_ms", "throughput", "timing_samples", "memory_rss"}
    assert calls[0]["runtime"] == BenchmarkRuntimeConfig(warmup_steps=2, bench_steps=5)
    assert calls[0]["condition_id"] == "legacy"
    assert calls[0]["checkpoint_sha256"] == "legacy-untracked"
