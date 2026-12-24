from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence
import time

import numpy as np
import torch


STAGE_A_TIMING_MARKS: tuple[str, ...] = (
    "h2d",
    "augmentation",
    "forward",
    "loss",
    "backward",
    "optimizer",
)

STAGE_B_TIMING_MARKS = ("h2d", "forward", "loss", "backward", "optimizer", "metrics")


def _summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
    }


@dataclass
class StageACudaTimer:
    """Collect a bounded CUDA-event trace without synchronizing every step."""

    device: torch.device
    warmup_steps: int = 10
    measured_steps: int = 50
    marks: tuple[str, ...] = STAGE_A_TIMING_MARKS
    _records: List[Dict[str, Any]] = field(default_factory=list, init=False)
    _current: Dict[str, Any] | None = field(default=None, init=False)
    _wall_started: float | None = field(default=None, init=False)
    _wall_seconds: float | None = field(default=None, init=False)

    @property
    def enabled(self) -> bool:
        return self.device.type == "cuda" and self.measured_steps > 0

    def begin(self, global_step: int, loader_wait_seconds: float) -> None:
        if not self.enabled or not (
            self.warmup_steps <= global_step < self.warmup_steps + self.measured_steps
        ):
            self._current = None
            return
        if not self._records:
            # Bounded measurement boundary, never a per-step synchronization.
            torch.cuda.synchronize(self.device)
            self._wall_started = time.perf_counter()
        start = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(self.device))
        self._current = {
            "events": [("start", start)],
            "loader_wait_ms": float(loader_wait_seconds) * 1000.0,
            "packets": 0,
            "flows": 0,
        }

    def mark(self, name: str) -> None:
        if self._current is None:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        self._current["events"].append((str(name), event))

    def finish(self, *, packets: int, flows: int) -> None:
        if self._current is None:
            return
        observed = tuple(name for name, _ in self._current["events"][1:])
        if observed != self.marks:
            raise RuntimeError(
                f"Stage A CUDA timing marks differ: expected={self.marks}, observed={observed}"
            )
        self._current["packets"] = int(packets)
        self._current["flows"] = int(flows)
        self._records.append(self._current)
        self._current = None
        if len(self._records) == self.measured_steps:
            self._records[-1]["events"][-1][1].synchronize()
            self._wall_seconds = time.perf_counter() - self._wall_started

    def finalize(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "measured_steps": 0}
        torch.cuda.synchronize(self.device)
        phase_values: Dict[str, List[float]] = {
            name: [] for name in ("loader_wait", *self.marks, "gpu_step")
        }
        packet_count = 0
        flow_count = 0
        for record in self._records:
            phase_values["loader_wait"].append(record["loader_wait_ms"])
            events = record["events"]
            for (previous_name, previous), (name, current) in zip(events, events[1:]):
                del previous_name
                phase_values[name].append(float(previous.elapsed_time(current)))
            phase_values["gpu_step"].append(float(events[0][1].elapsed_time(events[-1][1])))
            packet_count += int(record["packets"])
            flow_count += int(record["flows"])
        total_gpu_ms = float(sum(phase_values["gpu_step"]))
        return {
            "enabled": True,
            "warmup_steps": int(self.warmup_steps),
            "requested_measured_steps": int(self.measured_steps),
            "measured_steps": len(self._records),
            "packets": packet_count,
            "flows": flow_count,
            "phases": {name: _summary(values) for name, values in phase_values.items()},
            "throughput": {
                "steps_per_second": 1000.0 * len(self._records) / total_gpu_ms if total_gpu_ms else 0.0,
                "packets_per_second": 1000.0 * packet_count / total_gpu_ms if total_gpu_ms else 0.0,
                "flows_per_second": 1000.0 * flow_count / total_gpu_ms if total_gpu_ms else 0.0,
            },
            "wall_window": {
                "complete": self._wall_seconds is not None,
                "scope": "first measured batch after loading through last measured finish; includes intervening loading and epoch work",
                "elapsed_seconds": self._wall_seconds,
                "steps_per_second": len(self._records) / self._wall_seconds if self._wall_seconds else None,
                "packets_per_second": packet_count / self._wall_seconds if self._wall_seconds else None,
                "flows_per_second": flow_count / self._wall_seconds if self._wall_seconds else None,
            },
        }
