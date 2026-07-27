from __future__ import annotations

from pathlib import Path

import pytest

from ptt.config import apply_overrides, load_config
from ptt.pipeline import build_sparse_cfg


ROOT = Path(__file__).resolve().parents[1]


def test_public_training_config_loads_and_flattens() -> None:
    config = load_config(ROOT / "configs" / "ptt_sparse.yaml")
    assert config["dataset_name"] == "cstnet_tls_1.3"
    assert config["sparse_dispatch_mode"] == "grouped"
    assert config["topk_per_expert"] == 10
    runtime = build_sparse_cfg(config)
    assert runtime.root_path == "./data"


def test_overrides_parse_yaml_scalars_and_lists() -> None:
    updated = apply_overrides({"seed": 42}, ["seed=7", "enabled_layers=[ip, tcp]"])
    assert updated == {"seed": 7, "enabled_layers": ["ip", "tcp"]}


def test_invalid_override_is_rejected() -> None:
    with pytest.raises(ValueError, match="KEY=VALUE"):
        apply_overrides({}, ["seed"])
