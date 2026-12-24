from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from utils.field_value_codec import CODEC_VERSION, canonicalize_csv_token, is_canonical_csv_token
from utils.pcap_extract.schema import (
    FieldContract,
    load_field_contract,
    validate_canonical_field_value,
)


FORBIDDEN_EXACT_FIELDS = {"tls.handshake.extensions_server_name"}
FORBIDDEN_PREFIXES = ("tls.x509", "tls.alert", "tls.heartbeat")
TRANSIENT_FIELDS = {"tcp.stream"}
CLOSED_ENUM_FIELDS = {
    "tls.record.content_type",
    "tls.record.version",
    "tls.handshake.version",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_vocab(path: Path) -> dict[str, dict[str, int]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(field): {str(token): int(index) for token, index in values.items()}
        for field, values in payload.items()
        if isinstance(values, dict)
    }


def _expected_model_fields(config: dict[str, Any], contract: FieldContract) -> list[str]:
    contract_fields = set(contract.columns)
    return [
        field
        for field in config
        if field in contract_fields
        and field not in TRANSIENT_FIELDS
        and field not in FORBIDDEN_EXACT_FIELDS
        and not field.startswith(FORBIDDEN_PREFIXES)
    ]


def audit_split_dataset(
    split_dir: Path | str,
    *,
    config_path: Path | str,
    vocab_path: Path | str,
    contract_path: Path | str,
    chunksize: int = 100_000,
    max_tls_oov_rate: float = 0.05,
    packets_per_flow: int = 32,
) -> dict[str, Any]:
    split_root = Path(split_dir)
    config_file = Path(config_path)
    vocab_file = Path(vocab_path)
    contract_file = Path(contract_path)
    files = {
        "train": split_root / "train_set.csv",
        "validation": split_root / "validation_set.csv",
        "test": split_root / "test_set.csv",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing split files: {missing}")
    if not vocab_file.is_file():
        raise FileNotFoundError(vocab_file)

    contract = load_field_contract(contract_file)
    if contract.codec_version not in {None, CODEC_VERSION}:
        raise ValueError(
            f"contract codec mismatch: {contract.codec_version!r} != {CODEC_VERSION!r}"
        )
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))["field_embedding_config"]
    vocab = _load_vocab(vocab_file)
    headers = {name: list(pd.read_csv(path, nrows=0).columns) for name, path in files.items()}
    train_header = headers["train"]
    schema_aligned = all(header == train_header for header in headers.values())
    forbidden_fields = sorted(
        field
        for field in train_header
        if field in FORBIDDEN_EXACT_FIELDS or field.startswith(FORBIDDEN_PREFIXES)
    )
    expected_fields = _expected_model_fields(config, contract)
    missing_expected_fields = sorted(set(expected_fields) - set(train_header))
    constraint_fields = [
        field.name for field in contract.fields if field.constraints and field.name in train_header
    ]
    categorical_fields = [
        field
        for field in expected_fields
        if config[field].get("type") == "categorical" and field in vocab
    ]
    tls_fields = [field for field in expected_fields if field.startswith("tls.")]
    usecols = sorted(
        set(["stream_id", "label"] + expected_fields + constraint_fields + categorical_fields)
        & set(train_header)
    )

    split_reports: dict[str, Any] = {}
    flow_sets: dict[str, set[str]] = {}
    label_sets: dict[str, set[str]] = {}
    all_invalid = 0
    critical_oov_failures: list[str] = []
    for split_name, path in files.items():
        rows = 0
        nonempty = Counter()
        invalid = Counter()
        oov = Counter()
        categorical_nonempty = Counter()
        flow_packets: Counter[str] = Counter()
        flow_labels: dict[str, set[str]] = defaultdict(set)
        first_packet_presence: dict[str, set[str]] = {field: set() for field in tls_fields}

        for chunk in pd.read_csv(path, dtype=str, usecols=usecols, chunksize=chunksize):
            rows += len(chunk)
            for field in expected_fields:
                if field not in chunk:
                    continue
                values = chunk[field]
                mask = values.notna() & values.astype(str).str.strip().ne("")
                nonempty[field] += int(mask.sum())
            for field in constraint_fields:
                values = chunk[field].dropna().astype(str)
                spec = contract.field(field)
                for value, count in values.value_counts().items():
                    canonical = canonicalize_csv_token(field, value)
                    if (
                        not is_canonical_csv_token(field, value)
                        or not validate_canonical_field_value(spec, canonical)
                    ):
                        invalid[field] += int(count)
            for field in categorical_fields:
                values = chunk[field].dropna().astype(str)
                mapping = vocab[field]
                for value, count in values.value_counts().items():
                    canonical = canonicalize_csv_token(field, value)
                    categorical_nonempty[field] += int(count)
                    if canonical not in mapping or mapping.get(canonical, 0) == 0:
                        oov[field] += int(count)

            if "stream_id" in chunk and "label" in chunk:
                stream_values = chunk["stream_id"].fillna("__MISSING_STREAM__").astype(str)
                label_values = chunk["label"].fillna("__MISSING_LABEL__").astype(str)
                tls_arrays = {
                    field: chunk[field].notna().to_numpy() if field in chunk else None
                    for field in tls_fields
                }
                for index, (flow_id, label) in enumerate(zip(stream_values, label_values)):
                    flow_labels[flow_id].add(label)
                    if flow_packets[flow_id] < packets_per_flow:
                        for field, present_values in tls_arrays.items():
                            if present_values is not None and bool(present_values[index]):
                                first_packet_presence[field].add(flow_id)
                    flow_packets[flow_id] += 1

        flow_sets[split_name] = set(flow_packets)
        label_sets[split_name] = {label for labels in flow_labels.values() for label in labels}
        oov_rates = {
            field: (oov[field] / categorical_nonempty[field] if categorical_nonempty[field] else 0.0)
            for field in categorical_fields
        }
        if split_name != "train":
            for field, rate in oov_rates.items():
                limit = 0.0 if field in CLOSED_ENUM_FIELDS else max_tls_oov_rate
                if field.startswith("tls.") and rate > limit:
                    critical_oov_failures.append(f"{split_name}:{field}:{rate:.8f}>{limit:.8f}")
        all_invalid += sum(invalid.values())
        split_reports[split_name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "rows": rows,
            "flows": len(flow_packets),
            "labels": sorted(label_sets[split_name]),
            "multi_label_flows": sum(len(labels) != 1 for labels in flow_labels.values()),
            "nonempty_count": dict(sorted(nonempty.items())),
            "invalid_count": dict(sorted(invalid.items())),
            "categorical_nonempty_count": dict(sorted(categorical_nonempty.items())),
            "oov_count": dict(sorted(oov.items())),
            "oov_rate": dict(sorted(oov_rates.items())),
            "first_32_flow_presence_rate": {
                field: (len(flows) / len(flow_packets) if flow_packets else 0.0)
                for field, flows in sorted(first_packet_presence.items())
            },
        }

    overlaps = {
        "train_validation": len(flow_sets["train"] & flow_sets["validation"]),
        "train_test": len(flow_sets["train"] & flow_sets["test"]),
        "validation_test": len(flow_sets["validation"] & flow_sets["test"]),
    }
    gates = {
        "schema_aligned": schema_aligned,
        "required_model_fields_present": not missing_expected_fields,
        "forbidden_tls_fields_absent": not forbidden_fields,
        "stream_id_present": "stream_id" in train_header,
        "label_present": "label" in train_header,
        "zero_invalid_constrained_values": all_invalid == 0,
        "critical_tls_oov_within_limit": not critical_oov_failures,
        "zero_cross_split_flow_overlap": not any(overlaps.values()),
        "one_label_per_flow": all(
            report["multi_label_flows"] == 0 for report in split_reports.values()
        ),
        "class_coverage_all_splits": label_sets["train"] == label_sets["validation"] == label_sets["test"],
    }
    return {
        "format_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "codec_version": CODEC_VERSION,
        "split_dir": str(split_root.resolve()),
        "config": {"path": str(config_file.resolve()), "sha256": sha256_file(config_file)},
        "vocabulary": {"path": str(vocab_file.resolve()), "sha256": sha256_file(vocab_file)},
        "contract": {
            "path": str(contract_file.resolve()),
            "sha256": sha256_file(contract_file),
            "fingerprint": contract.fingerprint,
        },
        "thresholds": {"max_tls_oov_rate": max_tls_oov_rate, "packets_per_flow": packets_per_flow},
        "expected_model_fields": expected_fields,
        "missing_expected_fields": missing_expected_fields,
        "forbidden_fields": forbidden_fields,
        "critical_oov_failures": critical_oov_failures,
        "cross_split_flow_overlap": overlaps,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "splits": split_reports,
    }


def write_audit_report(report: dict[str, Any], output_path: Path | str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
