from __future__ import annotations

import pytest
import torch

from utils.metrics import calculate_per_class_metrics


def test_calculate_per_class_metrics_from_confusion_matrix() -> None:
    metrics = calculate_per_class_metrics(torch.tensor([[8, 2], [1, 9]]))

    assert metrics["precision"].tolist() == pytest.approx([8 / 9, 9 / 11])
    assert metrics["recall"].tolist() == pytest.approx([0.8, 0.9])
    assert metrics["f1"].tolist() == pytest.approx([16 / 19, 18 / 21])
    assert metrics["support"].tolist() == [10, 10]


def test_calculate_per_class_metrics_handles_empty_class() -> None:
    metrics = calculate_per_class_metrics(torch.tensor([[2, 0], [0, 0]]))

    assert metrics["precision"].tolist() == pytest.approx([1.0, 0.0])
    assert metrics["recall"].tolist() == pytest.approx([1.0, 0.0])
    assert metrics["f1"].tolist() == pytest.approx([1.0, 0.0])
    assert metrics["support"].tolist() == [2, 0]
