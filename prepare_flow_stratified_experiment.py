from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from utils.dataframe_tools import (
    generate_vocabulary_memory_optimized,
    global_stratified_split_memory_optimized,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scan(path: Path, *, chunksize: int, effective_packet_cap: int) -> dict[str, Any]:
    rows = 0
    flow_packets: Counter[str] = Counter()
    flow_labels: dict[str, set[str]] = defaultdict(set)
    label_packets: Counter[str] = Counter()
    header = list(pd.read_csv(path, nrows=0).columns)
    for chunk in pd.read_csv(
        path,
        dtype=str,
        usecols=["stream_id", "label"],
        chunksize=chunksize,
    ):
        chunk = chunk.dropna(subset=["stream_id", "label"])
        rows += len(chunk)
        label_packets.update(chunk["label"].astype(str))
        grouped = chunk.groupby(["stream_id", "label"], sort=False).size()
        for (flow_id, label), packet_count in grouped.items():
            flow_id = str(flow_id)
            flow_packets[flow_id] += int(packet_count)
            flow_labels[flow_id].add(str(label))

    label_flows: Counter[str] = Counter()
    per_label_effective_packets: Counter[str] = Counter()
    for flow_id, labels in flow_labels.items():
        if len(labels) != 1:
            continue
        label = next(iter(labels))
        label_flows[label] += 1
        per_label_effective_packets[label] += min(flow_packets[flow_id], effective_packet_cap)
    return {
        "rows": rows,
        "header": header,
        "flows": set(flow_packets),
        "flow_packets": flow_packets,
        "flow_labels": flow_labels,
        "label_packets": label_packets,
        "label_flows": label_flows,
        "effective_packets": sum(min(count, effective_packet_cap) for count in flow_packets.values()),
        "per_label_effective_packets": per_label_effective_packets,
    }


def _build_audit(
    source: Path,
    split_dir: Path,
    *,
    chunksize: int,
    effective_packet_cap: int,
    seed: int,
) -> dict[str, Any]:
    consolidated = _scan(source, chunksize=chunksize, effective_packet_cap=effective_packet_cap)
    files = {
        "train": split_dir / "train_set.csv",
        "validation": split_dir / "validation_set.csv",
        "test": split_dir / "test_set.csv",
    }
    splits = {
        name: _scan(path, chunksize=chunksize, effective_packet_cap=effective_packet_cap)
        for name, path in files.items()
    }
    flow_union = set().union(*(item["flows"] for item in splits.values()))
    overlaps = {
        "train_validation": len(splits["train"]["flows"] & splits["validation"]["flows"]),
        "train_test": len(splits["train"]["flows"] & splits["test"]["flows"]),
        "validation_test": len(splits["validation"]["flows"] & splits["test"]["flows"]),
    }
    labels = sorted(consolidated["label_flows"])
    per_label = {
        label: {
            "total_flows": int(consolidated["label_flows"][label]),
            "split_flows": {
                name: int(item["label_flows"].get(label, 0)) for name, item in splits.items()
            },
            "split_packets": {
                name: int(item["label_packets"].get(label, 0)) for name, item in splits.items()
            },
            "split_effective_packets_cap32": {
                name: int(item["per_label_effective_packets"].get(label, 0))
                for name, item in splits.items()
            },
        }
        for label in labels
    }
    gates = {
        "row_conservation": sum(item["rows"] for item in splits.values()) == consolidated["rows"],
        "stream_conservation": flow_union == consolidated["flows"],
        "zero_cross_split_overlap": not any(overlaps.values()),
        "one_label_per_stream": all(len(labels_for_flow) == 1 for labels_for_flow in consolidated["flow_labels"].values()),
        "class_coverage_all_splits": all(
            all(item["label_flows"].get(label, 0) > 0 for item in splits.values()) for label in labels
        ),
        "schema_alignment": all(item["header"] == consolidated["header"] for item in splits.values()),
    }
    total_flows = len(consolidated["flows"])
    return {
        "format_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": {
            "split_unit": "stream_id",
            "class_stratified": True,
            "flow_balance_mode": "count",
            "flow_length_bins": 4,
            "ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
            "random_state": seed,
            "effective_packet_cap": effective_packet_cap,
        },
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "consolidated": {
            "rows": consolidated["rows"],
            "flows": total_flows,
            "labels": len(labels),
        },
        "splits": {
            name: {
                "rows": item["rows"],
                "row_fraction": item["rows"] / consolidated["rows"],
                "flows": len(item["flows"]),
                "flow_fraction": len(item["flows"]) / total_flows,
                "effective_packets_cap32": item["effective_packets"],
            }
            for name, item in splits.items()
        },
        "cross_split_flow_overlap": overlaps,
        "per_label": per_label,
    }


def _categorical_fields(config_path: Path, csv_path: Path) -> list[str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["field_embedding_config"]
    header = set(pd.read_csv(csv_path, nrows=0).columns)
    excluded = {"eth.dst", "eth.src", "ip.src", "ip.dst", "tcp.reassembled_segments"}
    return [
        field
        for field, spec in config.items()
        if spec.get("type") == "categorical" and field not in excluded and field in header
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a flow-count-stratified PTT experiment dataset.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--config", type=Path, default=Path("Data/fields_embedding_configs_v1.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--effective-packet-cap", type=int, default=32)
    args = parser.parse_args()

    split_dir = args.output_root / "datasets_split" / args.dataset_name
    vocab_path = args.output_root / "categorical_vocabs" / f"{args.dataset_name}_vocabs.yaml"
    report_dir = args.output_root / "reports"
    audit_path = report_dir / f"{args.dataset_name}_split_audit.json"
    manifest_path = report_dir / f"{args.dataset_name}_split_manifest.json"
    split_has_files = split_dir.exists() and any(split_dir.iterdir())
    if split_has_files or vocab_path.exists() or audit_path.exists() or manifest_path.exists():
        raise FileExistsError("target experiment artifacts already exist; refusing to overwrite")

    split_dir.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    global_stratified_split_memory_optimized(
        str(args.source),
        str(split_dir),
        validation_size=0.1,
        test_size=0.1,
        chunk_size=args.chunksize,
        split_by_flow=True,
        flow_id_col="stream_id",
        stratify_by_flow_length=True,
        flow_length_bins=4,
        flow_balance_mode="count",
        random_state=args.seed,
        show_progress=True,
    )

    fields = _categorical_fields(args.config, split_dir / "train_set.csv")
    generate_vocabulary_memory_optimized(
        str(split_dir / "train_set.csv"),
        fields,
        str(vocab_path),
        chunk_size=args.chunksize,
    )
    audit = _build_audit(
        args.source,
        split_dir,
        chunksize=args.chunksize,
        effective_packet_cap=args.effective_packet_cap,
        seed=args.seed,
    )
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": args.dataset_name,
        "source": {"path": str(args.source.resolve()), "sha256": _sha256(args.source)},
        "config": {"path": str(args.config.resolve()), "sha256": _sha256(args.config)},
        "artifacts": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for name, path in {
                "train": split_dir / "train_set.csv",
                "validation": split_dir / "validation_set.csv",
                "test": split_dir / "test_set.csv",
                "vocab": vocab_path,
                "audit": audit_path,
            }.items()
        },
        "audit_passed": audit["all_gates_pass"],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit": str(audit_path), "manifest": str(manifest_path), "gates": audit["gates"]}))
    if not audit["all_gates_pass"]:
        raise RuntimeError("split audit failed")


if __name__ == "__main__":
    main()
