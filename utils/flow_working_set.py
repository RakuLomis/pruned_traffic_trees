from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


SELECTION_POLICY_FIRST_N = "first_n"


@dataclass(frozen=True)
class FlowWorkingSetPlan:
    packets_per_flow: int
    selection_policy: str
    retained_indices: np.ndarray
    retained_flow_ids: np.ndarray
    packet_positions: np.ndarray
    original_flow_ids: np.ndarray
    original_counts: np.ndarray
    retained_counts: np.ndarray

    @property
    def source_flow_count(self) -> int:
        return int(self.original_flow_ids.size)

    @property
    def effective_row_count(self) -> int:
        return int(self.retained_indices.size)


def plan_flow_working_set(
    flow_ids: Iterable[int],
    *,
    packets_per_flow: int,
    selection_policy: str = SELECTION_POLICY_FIRST_N,
) -> FlowWorkingSetPlan:
    """Return the exact ordered row set consumed by flow-centric first-N batching."""

    if isinstance(packets_per_flow, bool) or not isinstance(packets_per_flow, int):
        raise TypeError("packets_per_flow must be a positive integer")
    if packets_per_flow <= 0:
        raise ValueError("packets_per_flow must be a positive integer")
    if selection_policy != SELECTION_POLICY_FIRST_N:
        raise ValueError(f"unsupported packet selection policy: {selection_policy!r}")

    flow_to_compact: dict[int, int] = {}
    original_ids: list[int] = []
    flow_indices: list[list[int]] = []

    for row_index, raw_flow_id in enumerate(flow_ids):
        flow_id = int(raw_flow_id)
        compact_id = flow_to_compact.get(flow_id)
        if compact_id is None:
            compact_id = len(original_ids)
            flow_to_compact[flow_id] = compact_id
            original_ids.append(flow_id)
            flow_indices.append([])
        flow_indices[compact_id].append(row_index)

    original_counts = [len(indices) for indices in flow_indices]
    retained_counts = [min(len(indices), packets_per_flow) for indices in flow_indices]
    retained_indices: list[int] = []
    retained_flow_ids: list[int] = []
    packet_positions: list[int] = []
    for compact_id, indices in enumerate(flow_indices):
        retained = indices[:packets_per_flow]
        retained_indices.extend(retained)
        retained_flow_ids.extend([compact_id] * len(retained))
        packet_positions.extend(range(len(retained)))

    position_dtype = np.uint16 if packets_per_flow <= np.iinfo(np.uint16).max else np.uint32
    return FlowWorkingSetPlan(
        packets_per_flow=packets_per_flow,
        selection_policy=selection_policy,
        retained_indices=np.asarray(retained_indices, dtype=np.int64),
        retained_flow_ids=np.asarray(retained_flow_ids, dtype=np.int32),
        packet_positions=np.asarray(packet_positions, dtype=position_dtype),
        original_flow_ids=np.asarray(original_ids, dtype=np.int64),
        original_counts=np.asarray(original_counts, dtype=np.int64),
        retained_counts=np.asarray(retained_counts, dtype=np.int64),
    )


def estimate_ready_working_set_bytes(
    *,
    effective_rows: int,
    categorical_fields: int,
    numerical_fields: int,
    physical_fields: int,
    experts: int,
    label_dtype_bytes: int = 2,
    packet_position_dtype_bytes: int = 2,
) -> dict[str, int]:
    """Estimate uncompressed Tier-B array bytes for a planned working set."""

    values = {
        "categorical_values": effective_rows * categorical_fields * 4,
        "numerical_values": effective_rows * numerical_fields * 4,
        "field_presence_bits": effective_rows * ((physical_fields + 7) // 8),
        "expert_presence": effective_rows * experts,
        "labels": effective_rows * label_dtype_bytes,
        "flow_ids": effective_rows * 4,
        "source_row_indices": effective_rows * 8,
        "packet_positions": effective_rows * packet_position_dtype_bytes,
    }
    values["total"] = sum(values.values())
    return values
