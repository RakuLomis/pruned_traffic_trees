from __future__ import annotations

from typing import Sequence

import torch


class DeviceWeightedMetrics:
    """Accumulate detached, flow-weighted epoch sums without scalar reads."""

    def __init__(self, names: Sequence[str], weights: Sequence[float], device: torch.device):
        if len(names) != len(weights) or len(set(names)) != len(names):
            raise ValueError("metric names must be unique and match the weights")
        self.names = tuple(names)
        self.weights = torch.tensor(weights, dtype=torch.float64, device=device)
        self.totals = torch.zeros_like(self.weights)

    @torch.no_grad()
    def update(self, values: Sequence[torch.Tensor], count: int) -> None:
        if len(values) != len(self.names) or count < 0:
            raise ValueError("metric values/count do not match the accumulator")
        # Promote before weighting, matching the old Python double arithmetic.
        values64 = torch.stack([value.detach() for value in values]).to(dtype=torch.float64)
        self.totals.add_((values64 * self.weights) * count)

    def sums(self) -> dict[str, float]:
        return dict(zip(self.names, self.totals.cpu().tolist()))
