from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from utils.data_loader_ptga_le import GNNTrafficDataset
from utils.matrix_traffic_dataset import MatrixTrafficDataset
from utils.model_ready_cache import build_canonical_store, build_ready_store


def _build_fixture(tmp_path: Path):
    train = pd.DataFrame(
        {
            "label": ["a", "b", "a", "a", "b", "a"],
            "stream_id": ["f1", "f2", "f1", "f1", "f2", "f3"],
            "ip.len": ["10", "20", "30", "40", None, "50"],
            "tls.handshake.version": ["0303", None, "0x0303", "0304", "0303", "0303"],
            "tls.handshake.type": [None, "01", None, None, None, None],
        }
    )
    split_paths = {}
    for split, frame in {
        "train": train,
        "validation": train.iloc[:2].copy(),
        "test": train.iloc[2:4].copy(),
    }.items():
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
                    "tls.handshake.type": {"type": "categorical"},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    vocab_path = tmp_path / "vocab.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {
                "tls.handshake.version": {"__OOV__": 0, "303": 1, "304": 2},
                "tls.handshake.type": {"__OOV__": 0, "1": 1},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    canonical = build_canonical_store(
        dataset_name="fixture",
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=["ip.len", "tls.handshake.version", "tls.handshake.type"],
        label_names=["a", "b"],
        cache_root=tmp_path / "cache",
    )
    ready = build_ready_store(canonical, packets_per_flow=2)
    return train, config_path, vocab_path, ready


def test_matrix_dataset_batch_matches_csv_dataset(tmp_path: Path) -> None:
    train, config_path, vocab_path, ready = _build_fixture(tmp_path)
    label_to_id = {"a": 0, "b": 1}
    csv_frame = train.drop(columns=["tls.handshake.type"]).copy()
    csv_frame["label_id"] = csv_frame["label"].map(label_to_id)
    csv_dataset = GNNTrafficDataset(
        csv_frame,
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        enabled_layers=["ip", "tls"],
        use_ip_address=False,
        use_mac_address=False,
        use_port=False,
        backbone_mode="expert_local",
        enable_virtual_sink=True,
    )
    matrix_dataset = MatrixTrafficDataset(
        ready_dir=ready,
        split="train",
        view_field_names=["ip.len", "tls.handshake.version"],
        expected_packets_per_flow=2,
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        enabled_layers=["ip", "tls"],
        use_ip_address=False,
        use_mac_address=False,
        use_port=False,
        backbone_mode="expert_local",
        enable_virtual_sink=True,
        share_memory=False,
    )

    source_indices = matrix_dataset.source_row_indices.tolist()
    csv_batch = csv_dataset.collate_from_index(source_indices)
    matrix_batch = matrix_dataset.collate_from_index(list(range(len(matrix_dataset))))

    assert matrix_dataset.flow_ids.tolist() == csv_batch["flow_ids"].tolist()
    assert matrix_batch["flow_ids"].tolist() == csv_batch["flow_ids"].tolist()
    assert matrix_batch["packet_positions"].tolist() == [0, 1, 0, 1, 0]
    assert torch.equal(
        matrix_batch["packet_positions"], csv_batch["packet_positions"]
    )
    assert matrix_batch["expert_presence_names"] == csv_batch["expert_presence_names"]
    assert torch.equal(
        matrix_batch["expert_presence_mask"], csv_batch["expert_presence_mask"]
    )
    for expert in matrix_dataset.expert_names:
        assert torch.equal(matrix_batch[expert].edge_index, csv_batch[expert].edge_index)
        assert torch.equal(matrix_batch[expert].batch, csv_batch[expert].batch)
        assert torch.equal(matrix_batch[expert].y, csv_batch[expert].y)
        for field in matrix_dataset.expert_graphs[expert]["all_nodes"]:
            assert torch.equal(
                getattr(matrix_batch[expert], field),
                getattr(csv_batch[expert], field),
            )


def test_static_batch_structure_cache_is_bounded(tmp_path: Path) -> None:
    _, config_path, vocab_path, ready = _build_fixture(tmp_path)
    dataset = MatrixTrafficDataset(
        ready_dir=ready,
        split="train",
        view_field_names=["ip.len", "tls.handshake.version"],
        expected_packets_per_flow=2,
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        enabled_layers=["ip", "tls"],
        enable_virtual_sink=True,
        static_batch_cache_size=2,
        share_memory=False,
    )

    dataset.collate_from_index([0])
    dataset.collate_from_index([0, 1])
    dataset.collate_from_index([0, 1, 2])

    assert len(dataset._batch_structure_cache) == 2


def test_matrix_dataset_rejects_changed_view_vocabulary(tmp_path: Path) -> None:
    _, config_path, vocab_path, ready = _build_fixture(tmp_path)
    vocabulary = yaml.safe_load(vocab_path.read_text(encoding="utf-8"))
    vocabulary["tls.handshake.version"]["303"] = 99
    vocab_path.write_text(
        yaml.safe_dump(vocabulary, sort_keys=False), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="encoding contract mismatch"):
        MatrixTrafficDataset(
            ready_dir=ready,
            split="train",
            view_field_names=["ip.len", "tls.handshake.version"],
            expected_packets_per_flow=2,
            config_path=str(config_path),
            vocab_path=str(vocab_path),
            enabled_layers=["ip", "tls"],
            enable_virtual_sink=True,
            share_memory=False,
        )
