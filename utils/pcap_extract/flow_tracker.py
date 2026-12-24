from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Hashable


@dataclass
class DirectionState:
    next_seq: int | None = None
    pending: dict[int, bytes] = field(default_factory=dict)
    pending_bytes: int = 0
    truncated: bool = False


@dataclass
class FlowState:
    stream_id: int
    last_seen: float
    directions: dict[str, DirectionState] = field(
        default_factory=lambda: {"left_to_right": DirectionState(), "right_to_left": DirectionState()}
    )


@dataclass(frozen=True)
class ReassemblyResult:
    data: bytes
    stream_id: int
    truncated: bool
    evicted_flows: int = 0


class BoundedFlowTracker:
    def __init__(
        self,
        *,
        max_active_flows: int = 100_000,
        max_pending_bytes_per_direction: int = 1_048_576,
        idle_timeout_seconds: float = 300.0,
    ) -> None:
        if max_active_flows < 1 or max_pending_bytes_per_direction < 1 or idle_timeout_seconds <= 0:
            raise ValueError("flow tracker limits must be positive")
        self.max_active_flows = max_active_flows
        self.max_pending_bytes_per_direction = max_pending_bytes_per_direction
        self.idle_timeout_seconds = idle_timeout_seconds
        self._flows: OrderedDict[Hashable, FlowState] = OrderedDict()
        self._next_stream_id = 0
        self.eviction_count = 0

    @property
    def active_flow_count(self) -> int:
        return len(self._flows)

    @property
    def pending_byte_count(self) -> int:
        return sum(direction.pending_bytes for flow in self._flows.values() for direction in flow.directions.values())

    def _evict_idle(self, now: float) -> int:
        stale = [key for key, flow in self._flows.items() if now - flow.last_seen > self.idle_timeout_seconds]
        for key in stale:
            del self._flows[key]
        self.eviction_count += len(stale)
        return len(stale)

    def _flow(self, key: Hashable, now: float) -> tuple[FlowState, int]:
        evicted = self._evict_idle(now)
        flow = self._flows.pop(key, None)
        if flow is None:
            while len(self._flows) >= self.max_active_flows:
                self._flows.popitem(last=False)
                self.eviction_count += 1
                evicted += 1
            flow = FlowState(stream_id=self._next_stream_id, last_seen=now)
            self._next_stream_id += 1
        flow.last_seen = now
        self._flows[key] = flow
        return flow, evicted

    def feed(
        self,
        key: Hashable,
        direction: str,
        *,
        seq: int,
        payload: bytes,
        timestamp: float,
    ) -> ReassemblyResult:
        if direction not in {"left_to_right", "right_to_left"}:
            raise ValueError(f"invalid flow direction: {direction}")
        flow, evicted = self._flow(key, float(timestamp))
        state = flow.directions[direction]
        if not payload:
            return ReassemblyResult(b"", flow.stream_id, state.truncated, evicted)
        seq = int(seq) & 0xFFFFFFFF
        if state.next_seq is None:
            state.next_seq = seq
        assert state.next_seq is not None
        if seq < state.next_seq:
            overlap = state.next_seq - seq
            if overlap >= len(payload):
                return ReassemblyResult(b"", flow.stream_id, state.truncated, evicted)
            payload = payload[overlap:]
            seq = state.next_seq
        existing = state.pending.get(seq)
        if existing is None or len(payload) > len(existing):
            if existing is not None:
                state.pending_bytes -= len(existing)
            state.pending[seq] = payload
            state.pending_bytes += len(payload)
        if state.pending_bytes > self.max_pending_bytes_per_direction:
            state.pending.clear()
            state.pending_bytes = 0
            state.truncated = True
            return ReassemblyResult(b"", flow.stream_id, True, evicted)

        contiguous = bytearray()
        while state.next_seq in state.pending:
            part = state.pending.pop(state.next_seq)
            state.pending_bytes -= len(part)
            contiguous.extend(part)
            state.next_seq = (state.next_seq + len(part)) & 0xFFFFFFFF
        return ReassemblyResult(bytes(contiguous), flow.stream_id, state.truncated, evicted)
