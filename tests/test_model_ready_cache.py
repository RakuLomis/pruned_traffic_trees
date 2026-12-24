from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from utils.model_ready_cache import (
    build_canonical_store,
    build_ready_store,
    load_ready_manifest,
    resolve_ready_store,
)


def _fixture(tmp_path: Path):
    split_paths = {}
    frames = {
        "train": pd.DataFrame(
            {
                "label": ["a", "b", "a", "a", "b", "a"],
                "stream_id": ["f1", "f2", "f1", "f1", "f2", "f3"],
                "ip.len": ["10", "20", "30", "40", None, "50"],
                "tls.handshake.version": ["0303", None, "0x0303", "0304", "0303", "0303"],
            }
        ),
        "validation": pd.DataFrame(
            {
                "label": ["a", "a"],
                "stream_id": ["v1", "v1"],
                "ip.len": ["10", "11"],
                "tls.handshake.version": ["0303", None],
            }
        ),
        "test": pd.DataFrame(
            {
                "label": ["b", "b", "b"],
                "stream_id": ["t1", "t1", "t2"],
                "ip.len": ["12", "13", "14"],
                "tls.handshake.version": ["0303", "0304", None],
            }
        ),
    }
    for split, frame in frames.items():
        path = tmp_path / f"{split}.csv"
        frame.to_csv(path, index=False)
        split_paths[split] = path

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "field_embedding_config": {
                    "ip.len": {"type": "numerical"},
                    "tls.handshake.version": {"type": "categorical"},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    vocab_path = tmp_path / "vocab.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {"tls.handshake.version": {"__OOV__": 0, "303": 1, "304": 2}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return split_paths, config_path, vocab_path


def test_canonical_and_dynamic_ready_caches_preserve_first_k_semantics(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )

    ready_k1 = build_ready_store(canonical, packets_per_flow=1)
    ready_k2 = build_ready_store(canonical, packets_per_flow=2)
    manifest_k1 = load_ready_manifest(ready_k1, expected_packets_per_flow=1)
    manifest_k2 = load_ready_manifest(ready_k2, expected_packets_per_flow=2)

    assert ready_k1 != ready_k2
    assert manifest_k1["splits"]["train"]["effective_rows"] == 3
    assert manifest_k2["splits"]["train"]["effective_rows"] == 5

    with np.load(ready_k2 / "train.npz", allow_pickle=False) as arrays:
        assert arrays["source_row_indices"].tolist() == [0, 2, 1, 4, 5]
        assert arrays["flow_ids"].tolist() == [0, 0, 1, 1, 2]
        assert arrays["packet_positions"].tolist() == [0, 1, 0, 1, 0]
        assert arrays["categorical_values"].dtype == np.int32
        assert arrays["numerical_values"].dtype == np.float32
        assert arrays["categorical_values"][:, 0].tolist() == [1, 1, 0, 1, 1]
        assert arrays["expert_presence"].shape == (5, 2)


def test_ready_cache_can_be_derived_without_reopening_csv(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    for path in split_paths.values():
        path.unlink()

    ready = build_ready_store(canonical, packets_per_flow=4)
    assert load_ready_manifest(ready)["packets_per_flow"] == 4


def test_ready_cache_rejects_packet_hyperparameter_mismatch(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=2)

    with pytest.raises(ValueError, match="packets_per_flow mismatch"):
        load_ready_manifest(ready, expected_packets_per_flow=3)


def test_manifest_contains_no_pickle_dependent_metadata(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=2)
    payload = json.loads((ready / "manifest.json").read_text(encoding="utf-8"))

    assert payload["packet_selection_policy"] == "first_n"
    with np.load(ready / "train.npz", allow_pickle=False) as arrays:
        assert all(arrays[name].dtype != object for name in arrays.files)


def test_ready_manifest_uses_cache_local_artifact_names(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=2)

    manifest = load_ready_manifest(ready)
    for split in manifest["splits"].values():
        assert split["npz"]["file"].endswith(".npz")
        assert "path" not in split["npz"]


def test_incomplete_ready_target_is_not_silently_reused(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=3)
    (ready / "manifest.json").unlink()

    with pytest.raises(RuntimeError, match="incomplete ready cache target"):
        build_ready_store(canonical, packets_per_flow=3)


def test_resolver_derives_new_dynamic_k_from_canonical(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    for path in split_paths.values():
        path.unlink()

    ready = resolve_ready_store(
        cache_root=tmp_path / "cache",
        dataset_name="fixture",
        packets_per_flow=5,
        selection_policy="first_n",
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        config_path=config_path,
        vocab_path=vocab_path,
        use_port=True,
        cache_policy="build_if_missing",
    )

    assert ready.parent.name == "ready"
    assert load_ready_manifest(ready, expected_packets_per_flow=5)["canonical_dir"] == str(
        canonical.resolve()
    )


def test_resolver_require_rejects_missing_k(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )

    with pytest.raises(FileNotFoundError, match="no compatible model-ready cache"):
        resolve_ready_store(
            cache_root=tmp_path / "cache",
            dataset_name="fixture",
            packets_per_flow=99,
            selection_policy="first_n",
            field_names=["ip.len", "tls.handshake.version"],
            label_names=["a", "b"],
            config_path=config_path,
            vocab_path=vocab_path,
            use_port=True,
            cache_policy="require",
        )


def test_ready_loader_rejects_corrupted_npz(tmp_path: Path) -> None:
    split_paths, config_path, vocab_path = _fixture(tmp_path)
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=2)
    with (ready / "train.npz").open("ab") as stream:
        stream.write(b"corrupt")

    with pytest.raises(ValueError, match="size mismatch"):
        load_ready_manifest(ready)
