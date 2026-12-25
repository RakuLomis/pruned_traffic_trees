from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from utils.dataframe_tools import QuotedDumper
from utils.dataset_quality import sha256_file
from utils.field_value_codec import CODEC_VERSION, canonicalize_csv_token
from utils.pcap_extract.schema import load_field_contract


VOCAB_EXCLUDED_FIELDS = {
    "eth.dst",
    "eth.src",
    "ip.src",
    "ip.dst",
    "tcp.reassembled_segments",
}
MODEL_EXCLUDED_FIELDS = {
    "tcp.stream",
    "tcp.reassembled_segments",
    "tls.handshake.extensions_server_name",
}


def _fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _profile_fields(
    profile: str,
    *,
    model_config: dict[str, Any],
    contract_columns: set[str],
    lean_header: set[str],
    old_header: set[str],
    reference_fields: set[str] | None = None,
) -> list[str]:
    if profile == "lean_reference":
        surface = lean_header
    elif profile == "old_e0_common":
        surface = old_header
    elif profile == "tls_core_full":
        surface = contract_columns
    elif profile == "reference_view":
        if reference_fields is None:
            raise ValueError("reference_view profile requires reference_view_manifest")
        surface = reference_fields
    else:
        raise ValueError(f"unknown field profile: {profile}")
    return [
        field
        for field in model_config
        if field in contract_columns
        and field in surface
        and field not in MODEL_EXCLUDED_FIELDS
        and not field.startswith("tls.x509")
        and not field.startswith("tls.alert")
        and not field.startswith("tls.heartbeat")
    ]


def _apply_runtime_scope(fields: list[str], scope: dict[str, Any]) -> list[str]:
    enabled_layers = {str(layer) for layer in scope.get("enabled_layers", [])}
    scoped: list[str] = []
    for field in fields:
        layer = field.split(".", 1)[0]
        if enabled_layers and layer not in enabled_layers:
            continue
        if not scope.get("use_mac_address", True) and field in {"eth.src", "eth.dst"}:
            continue
        if not scope.get("use_ip_address", True) and field in {"ip.src", "ip.dst"}:
            continue
        if not scope.get("use_port", True) and field in {"tcp.srcport", "tcp.dstport"}:
            continue
        scoped.append(field)
    return scoped


def _train_nonempty_counts(
    train_path: Path,
    *,
    fields: list[str],
    labels: set[str] | None,
    chunksize: int,
) -> dict[str, int]:
    """Count non-null, non-blank training values for every candidate field."""

    counts = {field: 0 for field in fields}
    if not fields:
        return counts
    for chunk in pd.read_csv(
        train_path,
        dtype=str,
        usecols=["label", *fields],
        chunksize=chunksize,
    ):
        if labels is not None:
            chunk = chunk[chunk["label"].isin(labels)]
        for field in fields:
            values = chunk[field]
            counts[field] += int((values.notna() & values.astype(str).str.strip().ne("")).sum())
    return counts


def _build_vocab(
    train_path: Path,
    *,
    fields: list[str],
    labels: set[str] | None,
    model_config: dict[str, Any],
    chunksize: int,
) -> dict[str, dict[str, int]]:
    categorical = [
        field
        for field in fields
        if model_config[field].get("type") == "categorical"
        and field not in VOCAB_EXCLUDED_FIELDS
    ]
    values: dict[str, set[str]] = defaultdict(set)
    usecols = ["label", *categorical]
    for chunk in pd.read_csv(train_path, dtype=str, usecols=usecols, chunksize=chunksize):
        if labels is not None:
            chunk = chunk[chunk["label"].isin(labels)]
        for field in categorical:
            for value in chunk[field].dropna().unique():
                token = canonicalize_csv_token(field, value)
                if token is not None:
                    values[field].add(token)
    vocab: dict[str, dict[str, int]] = {}
    for field in categorical:
        vocab[field] = {token: index + 1 for index, token in enumerate(sorted(values[field]))}
        vocab[field]["__OOV__"] = 0
    return vocab


def _scan_view(
    path: Path,
    *,
    labels: set[str] | None,
    fields: list[str],
    vocab: dict[str, dict[str, int]],
    chunksize: int,
) -> dict[str, Any]:
    rows = 0
    flows: set[str] = set()
    observed_labels: set[str] = set()
    oov = Counter()
    nonempty = Counter()
    usecols = ["label", "stream_id", *fields]
    for chunk in pd.read_csv(path, dtype=str, usecols=usecols, chunksize=chunksize):
        if labels is not None:
            chunk = chunk[chunk["label"].isin(labels)]
        rows += len(chunk)
        flows.update(chunk["stream_id"].dropna().astype(str))
        observed_labels.update(chunk["label"].dropna().astype(str))
        for field, mapping in vocab.items():
            for value, count in chunk[field].dropna().astype(str).value_counts().items():
                nonempty[field] += int(count)
                token = canonicalize_csv_token(field, value)
                if token not in mapping or mapping.get(token, 0) == 0:
                    oov[field] += int(count)
    return {
        "rows": rows,
        "flows": len(flows),
        "flow_ids": flows,
        "labels": sorted(observed_labels),
        "oov_rate": {
            field: (oov[field] / nonempty[field] if nonempty[field] else 0.0)
            for field in sorted(vocab)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare non-materialized D0-D3 TLS ablation views.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--matrix", type=Path, default=Path("configs/cstnet_tls_core_v2_experiment_matrix.yaml")
    )
    parser.add_argument(
        "--reference-view-manifest",
        type=Path,
        default=None,
        help="Optional override for reference_view_manifest in cross-dataset matrices.",
    )
    parser.add_argument("--lean-reference-split", type=Path, default=None)
    parser.add_argument("--old-reference-split", type=Path, default=None)
    parser.add_argument(
        "--views",
        nargs="+",
        default=None,
        help="Optional subset of view IDs to generate (e.g., D2 D3). Defaults to all views in matrix.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    matrix_path = args.matrix
    if not matrix_path.is_file():
        fallback_matrix = Path("configs") / matrix_path.name
        if fallback_matrix.is_file():
            matrix_path = fallback_matrix
    args.matrix = matrix_path
    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    dataset = str(matrix["base_dataset"])
    split_dir = args.data_root / "datasets_split" / dataset
    files = {
        "train": split_dir / "train_set.csv",
        "validation": split_dir / "validation_set.csv",
        "test": split_dir / "test_set.csv",
    }
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    contract_path = Path(matrix["contract"])
    config_path = Path(matrix["model_config"])
    contract = load_field_contract(contract_path)
    model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["field_embedding_config"]
    base_header = set(pd.read_csv(files["train"], nrows=0).columns)
    selected_views = (
        {vid: matrix["views"][vid] for vid in args.views}
        if args.views
        else dict(matrix["views"])
    )
    needed_profiles = {str(spec["field_profile"]) for spec in selected_views.values()}
    lean_path = (args.lean_reference_split / "train_set.csv") if args.lean_reference_split is not None else None
    old_path = (args.old_reference_split / "train_set.csv") if args.old_reference_split is not None else None
    if "lean_reference" in needed_profiles and (lean_path is None or not lean_path.is_file()):
        raise ValueError("--lean-reference-split is required when generating lean_reference views (e.g. D0).")
    if "old_e0_common" in needed_profiles and (old_path is None or not old_path.is_file()):
        raise ValueError("--old-reference-split is required when generating old_e0_common views (e.g. D1).")
    lean_header = set(pd.read_csv(lean_path, nrows=0).columns) if (lean_path is not None and lean_path.is_file()) else set()
    old_header = set(pd.read_csv(old_path, nrows=0).columns) if (old_path is not None and old_path.is_file()) else set()
    common_labels = {str(label) for label in matrix["common_23_labels"]}
    training_contract = dict(matrix["fixed_training_contract"])
    reference_view_path = (
        args.reference_view_manifest
        if args.reference_view_manifest is not None
        else (
            Path(matrix["reference_view_manifest"])
            if matrix.get("reference_view_manifest")
            else None
        )
    )
    if reference_view_path is not None and not reference_view_path.is_file():
        fallback_ref = (
            args.data_root
            / "reports"
            / "cstnet_tls_1.3_tls_core_v2_ablation_views"
            / "D2_manifest.json"
        )
        if fallback_ref.is_file():
            reference_view_path = fallback_ref
    reference_fields = None
    if reference_view_path is not None:
        reference_view = json.loads(reference_view_path.read_text(encoding="utf-8"))
        reference_fields = {
            str(field) for field in reference_view.get("include_field_names", [])
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    references_meta: dict[str, Any] = {}
    if lean_path is not None and lean_path.is_file():
        references_meta["lean"] = _fingerprint(lean_path)
    if old_path is not None and old_path.is_file():
        references_meta["old_e0"] = _fingerprint(old_path)
    summary: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "codec_version": CODEC_VERSION,
        "matrix": _fingerprint(args.matrix),
        "contract": {**_fingerprint(contract_path), "fingerprint": contract.fingerprint},
        "model_config": _fingerprint(config_path),
        "references": references_meta,
        "views": {},
    }
    if reference_view_path is not None:
        summary["references"]["view_manifest"] = _fingerprint(reference_view_path)
    for view_id, spec in selected_views.items():
        labels = common_labels if spec["labels"] == "common_23" else None
        fields = _profile_fields(
            str(spec["field_profile"]),
            model_config=model_config,
            contract_columns=set(contract.columns),
            lean_header=lean_header,
            old_header=old_header,
            reference_fields=reference_fields,
        )
        candidate_fields = _apply_runtime_scope(fields, training_contract)
        missing_fields = sorted(set(candidate_fields) - base_header)
        present_candidate_fields = [field for field in candidate_fields if field in base_header]
        train_nonempty_counts = _train_nonempty_counts(
            files["train"],
            fields=present_candidate_fields,
            labels=labels,
            chunksize=args.chunksize,
        )
        dropped_train_all_empty_fields = [
            field for field in present_candidate_fields if train_nonempty_counts[field] == 0
        ]
        fields = [
            field for field in present_candidate_fields if train_nonempty_counts[field] > 0
        ]
        vocab = _build_vocab(
            files["train"],
            fields=fields,
            labels=labels,
            model_config=model_config,
            chunksize=args.chunksize,
        )
        vocab_path = args.output_dir / f"{view_id}_vocabs.yaml"
        with vocab_path.open("w", encoding="utf-8") as stream:
            yaml.dump(vocab, stream, Dumper=QuotedDumper, sort_keys=False, allow_unicode=True)
        view_config_path = args.output_dir / f"{view_id}_field_config.yaml"
        view_config = {
            "field_embedding_config": {
                field: model_config[field]
                for field in fields
            }
        }
        with view_config_path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(view_config, stream, sort_keys=False, allow_unicode=True)
        scans = {
            name: _scan_view(
                path,
                labels=labels,
                fields=fields,
                vocab=vocab,
                chunksize=args.chunksize,
            )
            for name, path in files.items()
        }
        overlaps = {
            "train_validation": len(scans["train"]["flow_ids"] & scans["validation"]["flow_ids"]),
            "train_test": len(scans["train"]["flow_ids"] & scans["test"]["flow_ids"]),
            "validation_test": len(scans["validation"]["flow_ids"] & scans["test"]["flow_ids"]),
        }
        target_labels = common_labels if labels is not None else set(scans["train"]["labels"])
        tls_eval_oov_max_rate = float(
            spec.get(
                "tls_eval_oov_max_rate",
                matrix.get("tls_eval_oov_max_rate", 0.05),
            )
        )
        if not 0.0 <= tls_eval_oov_max_rate <= 1.0:
            raise ValueError("tls_eval_oov_max_rate must be in [0, 1]")
        high_tls_oov = [
            f"{split}:{field}:{rate:.8f}"
            for split in ("validation", "test")
            for field, rate in scans[split]["oov_rate"].items()
            if field.startswith("tls.") and rate > tls_eval_oov_max_rate
        ]
        gates = {
            "all_fields_present": not missing_fields,
            "zero_flow_overlap": not any(overlaps.values()),
            "label_coverage": all(set(scan["labels"]) == target_labels for scan in scans.values()),
            "train_all_empty_fields_removed": not (
                set(fields) & set(dropped_train_all_empty_fields)
            ),
            "train_oov_zero": all(rate == 0.0 for rate in scans["train"]["oov_rate"].values()),
            "tls_eval_oov_within_5pct": not high_tls_oov,
        }
        serializable_scans = {
            name: {key: value for key, value in scan.items() if key != "flow_ids"}
            for name, scan in scans.items()
        }
        view_manifest = {
            "view_id": view_id,
            "description": spec["description"],
            "base_dataset": dataset,
            "fixed_training_contract": training_contract,
            "candidate_field_names": candidate_fields,
            "include_field_names": fields,
            # Freeze the resolved label universe even for an "all labels" view.
            # The NPZ backend requires an explicit mapping so class ids cannot
            # depend on split scan order or on labels added after this audit.
            "include_label_names": sorted(target_labels),
            "vocab_path": vocab_path.as_posix(),
            "vocab_filename": vocab_path.name,
            "vocabulary_fingerprint": _fingerprint(vocab_path),
            "field_config_path": view_config_path.as_posix(),
            "field_config_filename": view_config_path.name,
            "field_config_fingerprint": _fingerprint(view_config_path),
            "missing_fields": missing_fields,
            "train_nonempty_counts": train_nonempty_counts,
            "dropped_train_all_empty_fields": dropped_train_all_empty_fields,
            "high_tls_oov": high_tls_oov,
            "tls_eval_oov_max_rate": tls_eval_oov_max_rate,
            "cross_split_flow_overlap": overlaps,
            "splits": serializable_scans,
            "gates": gates,
            "all_gates_pass": all(gates.values()),
        }
        manifest_path = args.output_dir / f"{view_id}_manifest.json"
        manifest_path.write_text(
            json.dumps(view_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary["views"][view_id] = {
            "manifest": _fingerprint(manifest_path),
            "all_gates_pass": view_manifest["all_gates_pass"],
            "field_count": len(fields),
            "label_count": len(target_labels),
        }
    summary["all_gates_pass"] = all(view["all_gates_pass"] for view in summary["views"].values())
    summary_path = args.output_dir / "matrix_manifest.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(summary_path), "views": summary["views"]}, ensure_ascii=False))
    if not summary["all_gates_pass"]:
        raise RuntimeError("one or more ablation views failed quality gates")


if __name__ == "__main__":
    main()
