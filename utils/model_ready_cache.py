from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from utils.dataset_quality import sha256_file
from utils.field_matrix_encoder import ENCODER_VERSION, encode_field_series
from utils.field_value_codec import CODEC_VERSION
from utils.flow_working_set import (
    SELECTION_POLICY_FIRST_N,
    estimate_ready_working_set_bytes,
    plan_flow_working_set,
)


CACHE_SCHEMA_VERSION = 2
SPLIT_FILENAMES = {
    "train": "train_set.csv",
    "validation": "validation_set.csv",
    "test": "test_set.csv",
}
MISSING_TOKENS = {"", "nan", "none", "null", "__oov__", "<nan>"}


def _stable_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "sha256": sha256_file(path),
    }


def _artifact_fingerprint(path: Path) -> dict[str, Any]:
    """Fingerprint a cache-local artifact without persisting a temporary path."""

    stat = path.stat()
    return {
        "file": path.name,
        "size_bytes": int(stat.st_size),
        "sha256": sha256_file(path),
    }


def _field_present(values: pd.Series) -> np.ndarray:
    present = values.notna()
    if values.dtype == object:
        text = values.astype(str).str.strip().str.lower()
        present = present & ~text.isin(MISSING_TOKENS)
    return present.fillna(False).to_numpy(dtype=np.uint8)


def _expert_for_field(field_name: str) -> str:
    if field_name.startswith("eth."):
        return "eth"
    if field_name.startswith("ip."):
        return "ip"
    if field_name.startswith("tcp.options."):
        return "tcp_options"
    if field_name.startswith("tcp."):
        return "tcp_core"
    if field_name.startswith("tls.record."):
        return "tls_record"
    if field_name.startswith("tls.handshake."):
        return "tls_handshake"
    if field_name.startswith("tls.x509"):
        return "tls_x509"
    return field_name.split(".", 1)[0]


def _load_config(path: Path) -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = payload.get("field_embedding_config", {})
    return {str(field): dict(value) for field, value in config.items()}


def _load_vocab(path: Path) -> dict[str, dict[Any, int]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(field): {token: int(index) for token, index in values.items()}
        for field, values in payload.items()
        if isinstance(values, dict)
    }


def field_encoding_fingerprints(
    *,
    config_path: Path,
    vocab_path: Path,
    field_names: Sequence[str],
    use_port: bool,
) -> dict[str, str]:
    """Return field-scoped encoder fingerprints safe for superset cache reuse."""

    config = _load_config(Path(config_path))
    vocab = _load_vocab(Path(vocab_path))
    fingerprints: dict[str, str] = {}
    for field in field_names:
        field = str(field)
        vocabulary = [
            {
                "token_type": type(token).__name__,
                "token": str(token),
                "index": int(index),
            }
            for token, index in sorted(
                vocab.get(field, {}).items(),
                key=lambda item: (type(item[0]).__name__, str(item[0])),
            )
        ]
        fingerprints[field] = _stable_hash(
            {
                "field": field,
                "config": config.get(field),
                "vocabulary": vocabulary,
                "use_port": bool(use_port) if field in {"tcp.srcport", "tcp.dstport"} else None,
                "encoder_version": ENCODER_VERSION,
                "codec_version": CODEC_VERSION,
            }
        )
    return fingerprints


def _atomic_directory(parent: Path, target: Path):
    class _AtomicDirectory:
        def __enter__(self):
            parent.mkdir(parents=True, exist_ok=True)
            self.path = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
            return self.path

        def __exit__(self, exc_type, exc, traceback):
            if exc_type is not None:
                shutil.rmtree(self.path, ignore_errors=True)
                return False
            if target.exists():
                shutil.rmtree(self.path, ignore_errors=True)
                return False
            os.replace(self.path, target)
            return False

    return _AtomicDirectory()


def _save_array(path: Path, array: np.ndarray) -> dict[str, Any]:
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    return {
        "file": path.name,
        "dtype": str(array.dtype),
        "shape": [int(value) for value in array.shape],
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def canonical_cache_identity(
    *,
    dataset_name: str,
    split_paths: Mapping[str, Path],
    config_path: Path,
    vocab_path: Path,
    field_names: Sequence[str],
    label_names: Sequence[str],
    use_port: bool = True,
) -> tuple[str, dict[str, Any]]:
    encoding_fingerprints = field_encoding_fingerprints(
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=field_names,
        use_port=use_port,
    )
    identity = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "dataset_name": str(dataset_name),
        "source_splits": {
            name: _file_fingerprint(Path(path)) for name, path in sorted(split_paths.items())
        },
        "config": _file_fingerprint(config_path),
        "vocabulary": _file_fingerprint(vocab_path),
        "field_names": [str(field) for field in field_names],
        "label_names": sorted(str(label) for label in label_names),
        "use_port": bool(use_port),
        "field_encoding_fingerprints": encoding_fingerprints,
        "encoder_version": ENCODER_VERSION,
        "codec_version": CODEC_VERSION,
        "missing_tokens": sorted(MISSING_TOKENS),
    }
    return _stable_hash(identity), identity


def build_canonical_store(
    *,
    dataset_name: str,
    split_paths: Mapping[str, Path],
    config_path: Path,
    vocab_path: Path,
    field_names: Sequence[str],
    label_names: Sequence[str],
    cache_root: Path,
    use_port: bool = True,
) -> Path:
    """Build the K-independent encoded NPY store and return its directory."""

    split_paths = {str(name): Path(path) for name, path in split_paths.items()}
    config_path = Path(config_path)
    vocab_path = Path(vocab_path)
    cache_root = Path(cache_root)
    ordered_fields = [str(field) for field in field_names]
    if len(ordered_fields) != len(set(ordered_fields)):
        raise ValueError("field_names must not contain duplicates")
    allowed_labels = {str(label) for label in label_names}
    if not allowed_labels:
        raise ValueError("label_names must not be empty")

    fingerprint, identity = canonical_cache_identity(
        dataset_name=dataset_name,
        split_paths=split_paths,
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=ordered_fields,
        label_names=sorted(allowed_labels),
        use_port=use_port,
    )
    target = cache_root / dataset_name / "canonical" / fingerprint
    if (target / "manifest.json").is_file():
        return target
    if target.exists():
        raise RuntimeError(f"incomplete canonical cache target exists: {target}")

    config = _load_config(config_path)
    vocab = _load_vocab(vocab_path)
    missing_config = [field for field in ordered_fields if field not in config]
    if missing_config:
        raise ValueError(f"fields missing from config: {missing_config}")
    unsupported = [
        field
        for field in ordered_fields
        if config[field].get("type") not in {"categorical", "numerical"}
    ]
    if unsupported:
        raise ValueError(f"matrix cache v1 does not support field types: {unsupported}")

    categorical_fields = [
        field for field in ordered_fields if config[field].get("type") == "categorical"
    ]
    numerical_fields = [
        field for field in ordered_fields if config[field].get("type") == "numerical"
    ]
    missing_vocab = [field for field in categorical_fields if field not in vocab]
    if missing_vocab:
        raise ValueError(f"categorical fields missing from vocabulary: {missing_vocab}")

    label_to_id = {label: index for index, label in enumerate(sorted(allowed_labels))}
    parent = target.parent
    with _atomic_directory(parent, target) as temporary:
        split_manifests: dict[str, Any] = {}
        for split_name, csv_path in split_paths.items():
            usecols = ["label", "stream_id", *ordered_fields]
            header = set(pd.read_csv(csv_path, nrows=0).columns)
            missing_columns = [field for field in usecols if field not in header]
            if missing_columns:
                raise ValueError(f"{split_name} missing columns: {missing_columns}")
            frame = pd.read_csv(csv_path, dtype=str, usecols=usecols, low_memory=False)
            frame.insert(0, "__source_row_index__", np.arange(len(frame), dtype=np.int64))
            frame = frame[frame["label"].astype(str).isin(allowed_labels)].reset_index(drop=True)
            labels = frame["label"].astype(str).map(label_to_id).to_numpy(dtype=np.int32)
            flow_codes, _ = pd.factorize(
                frame["stream_id"].fillna("__MISSING_STREAM__").astype(str),
                sort=False,
            )

            categorical_columns: list[np.ndarray] = []
            numerical_columns: list[np.ndarray] = []
            presence_columns: list[np.ndarray] = []
            for field in ordered_fields:
                presence_columns.append(_field_present(frame[field]))
                encoded = encode_field_series(
                    field_name=field,
                    values=frame[field],
                    field_config=config[field],
                    vocab_maps=vocab,
                    port_fields={"tcp.srcport", "tcp.dstport"},
                    decimal_fields={"tcp.stream"},
                    use_port=use_port,
                    torch_long_max=int(np.iinfo(np.int64).max),
                    obfuscation_config=None,
                )
                if encoded is None:
                    raise ValueError(f"field could not be encoded: {field}")
                values = encoded.to_numpy()
                if field in categorical_fields:
                    categorical_columns.append(values.astype(np.int32, copy=False))
                else:
                    numerical_columns.append(values.astype(np.float32, copy=False))

            rows = len(frame)
            categorical_matrix = (
                np.column_stack(categorical_columns).astype(np.int32, copy=False)
                if categorical_columns
                else np.empty((rows, 0), dtype=np.int32)
            )
            numerical_matrix = (
                np.column_stack(numerical_columns).astype(np.float32, copy=False)
                if numerical_columns
                else np.empty((rows, 0), dtype=np.float32)
            )
            field_presence = np.column_stack(presence_columns).astype(np.uint8, copy=False)
            packed_presence = np.packbits(field_presence, axis=1, bitorder="little")

            split_dir = temporary / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            arrays = {
                "categorical": _save_array(split_dir / "categorical.npy", categorical_matrix),
                "numerical": _save_array(split_dir / "numerical.npy", numerical_matrix),
                "field_presence_bits": _save_array(
                    split_dir / "field_presence_bits.npy", packed_presence
                ),
                "labels": _save_array(split_dir / "labels.npy", labels),
                "flow_ids": _save_array(
                    split_dir / "flow_ids.npy", flow_codes.astype(np.int32, copy=False)
                ),
                "source_row_indices": _save_array(
                    split_dir / "source_row_indices.npy",
                    frame["__source_row_index__"].to_numpy(dtype=np.int64),
                ),
            }
            split_manifests[split_name] = {
                "rows": int(rows),
                "flows": int(np.unique(flow_codes).size),
                "arrays": arrays,
            }

        manifest = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "canonical",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fingerprint": fingerprint,
            "identity": identity,
            "dataset_name": dataset_name,
            "field_names": ordered_fields,
            "categorical_fields": categorical_fields,
            "numerical_fields": numerical_fields,
            "field_to_expert": {
                field: _expert_for_field(field) for field in ordered_fields
            },
            "label_to_id": label_to_id,
            "use_port": bool(use_port),
            "field_encoding_fingerprints": identity["field_encoding_fingerprints"],
            "splits": split_manifests,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return target


def ready_cache_identity(
    *,
    canonical_fingerprint: str,
    packets_per_flow: int,
    selection_policy: str,
) -> tuple[str, dict[str, Any]]:
    identity = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "canonical_fingerprint": str(canonical_fingerprint),
        "packets_per_flow": int(packets_per_flow),
        "packet_selection_policy": str(selection_policy),
        "compact_dtype_policy": "cat-int32_num-float32_v1",
    }
    return _stable_hash(identity), identity


def build_ready_store(
    canonical_dir: Path,
    *,
    packets_per_flow: int,
    selection_policy: str = SELECTION_POLICY_FIRST_N,
) -> Path:
    """Derive a K-specific compact NPZ store without reopening source CSV files."""

    canonical_dir = Path(canonical_dir)
    canonical_manifest = json.loads(
        (canonical_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if canonical_manifest.get("cache_kind") != "canonical":
        raise ValueError("canonical_dir does not contain a canonical cache")
    fingerprint, identity = ready_cache_identity(
        canonical_fingerprint=str(canonical_manifest["fingerprint"]),
        packets_per_flow=packets_per_flow,
        selection_policy=selection_policy,
    )
    dataset_name = str(canonical_manifest["dataset_name"])
    cache_root = canonical_dir.parents[2]
    target = cache_root / dataset_name / "ready" / fingerprint
    if (target / "manifest.json").is_file():
        return target
    if target.exists():
        raise RuntimeError(f"incomplete ready cache target exists: {target}")

    field_names = list(canonical_manifest["field_names"])
    categorical_fields = list(canonical_manifest["categorical_fields"])
    numerical_fields = list(canonical_manifest["numerical_fields"])
    field_to_expert = dict(canonical_manifest["field_to_expert"])
    expert_names = sorted(set(field_to_expert.values()))
    expert_field_indices = {
        expert: [
            index
            for index, field in enumerate(field_names)
            if field_to_expert[field] == expert
        ]
        for expert in expert_names
    }

    with _atomic_directory(target.parent, target) as temporary:
        split_manifests: dict[str, Any] = {}
        for split_name in canonical_manifest["splits"]:
            split_dir = canonical_dir / split_name
            arrays = {
                name: np.load(split_dir / filename, mmap_mode="r", allow_pickle=False)
                for name, filename in {
                    "categorical_values": "categorical.npy",
                    "numerical_values": "numerical.npy",
                    "field_presence_bits": "field_presence_bits.npy",
                    "labels": "labels.npy",
                    "flow_ids": "flow_ids.npy",
                    "source_row_indices": "source_row_indices.npy",
                }.items()
            }
            plan = plan_flow_working_set(
                arrays["flow_ids"],
                packets_per_flow=packets_per_flow,
                selection_policy=selection_policy,
            )
            indices = plan.retained_indices
            selected_presence_bits = np.asarray(arrays["field_presence_bits"][indices])
            selected_presence = np.unpackbits(
                selected_presence_bits,
                axis=1,
                count=len(field_names),
                bitorder="little",
            )
            expert_presence = np.column_stack(
                [
                    selected_presence[:, expert_field_indices[expert]].any(axis=1)
                    for expert in expert_names
                ]
            ).astype(np.uint8, copy=False)
            output_arrays = {
                "categorical_values": np.asarray(arrays["categorical_values"][indices], dtype=np.int32),
                "numerical_values": np.asarray(arrays["numerical_values"][indices], dtype=np.float32),
                "field_presence_bits": selected_presence_bits.astype(np.uint8, copy=False),
                "expert_presence": expert_presence,
                "labels": np.asarray(arrays["labels"][indices], dtype=np.int32),
                "flow_ids": plan.retained_flow_ids,
                "source_row_indices": np.asarray(
                    arrays["source_row_indices"][indices], dtype=np.int64
                ),
                "packet_positions": plan.packet_positions,
            }
            npz_path = temporary / f"{split_name}.npz"
            np.savez_compressed(npz_path, **output_arrays)
            estimate = estimate_ready_working_set_bytes(
                effective_rows=plan.effective_row_count,
                categorical_fields=len(categorical_fields),
                numerical_fields=len(numerical_fields),
                physical_fields=len(field_names),
                experts=len(expert_names),
                label_dtype_bytes=4,
                packet_position_dtype_bytes=plan.packet_positions.dtype.itemsize,
            )
            split_manifests[split_name] = {
                "source_rows": int(arrays["flow_ids"].shape[0]),
                "source_flows": plan.source_flow_count,
                "effective_rows": plan.effective_row_count,
                "effective_ratio": (
                    float(plan.effective_row_count / arrays["flow_ids"].shape[0])
                    if arrays["flow_ids"].shape[0]
                    else 0.0
                ),
                "original_counts": {
                    "min": int(plan.original_counts.min()) if plan.original_counts.size else 0,
                    "max": int(plan.original_counts.max()) if plan.original_counts.size else 0,
                },
                "estimated_uncompressed_bytes": estimate,
                "npz": _artifact_fingerprint(npz_path),
                "arrays": {
                    name: {
                        "dtype": str(array.dtype),
                        "shape": [int(value) for value in array.shape],
                    }
                    for name, array in output_arrays.items()
                },
            }

        manifest = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "ready",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fingerprint": fingerprint,
            "identity": identity,
            "dataset_name": dataset_name,
            "canonical_dir": str(canonical_dir.resolve()),
            "canonical_fingerprint": canonical_manifest["fingerprint"],
            "packets_per_flow": int(packets_per_flow),
            "packet_selection_policy": selection_policy,
            "field_names": field_names,
            "categorical_fields": categorical_fields,
            "numerical_fields": numerical_fields,
            "field_to_expert": field_to_expert,
            "expert_names": expert_names,
            "label_to_id": canonical_manifest["label_to_id"],
            "use_port": canonical_manifest["use_port"],
            "field_encoding_fingerprints": canonical_manifest[
                "field_encoding_fingerprints"
            ],
            "splits": split_manifests,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return target


def load_ready_manifest(
    ready_dir: Path,
    *,
    expected_packets_per_flow: int | None = None,
    verify_artifacts: bool = True,
) -> dict[str, Any]:
    ready_dir = Path(ready_dir)
    manifest = json.loads((ready_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("cache_kind") != "ready":
        raise ValueError("cache is not a ready working set")
    if manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("unsupported model-ready cache schema")
    if (
        expected_packets_per_flow is not None
        and int(manifest["packets_per_flow"]) != int(expected_packets_per_flow)
    ):
        raise ValueError(
            "packets_per_flow mismatch: "
            f"cache={manifest['packets_per_flow']} requested={expected_packets_per_flow}"
        )
    if verify_artifacts:
        for split_name, details in manifest.get("splits", {}).items():
            artifact = details.get("npz", {})
            artifact_path = ready_dir / str(artifact.get("file", f"{split_name}.npz"))
            if not artifact_path.is_file():
                raise FileNotFoundError(f"model-ready split artifact is missing: {artifact_path}")
            expected_size = int(artifact.get("size_bytes", -1))
            if artifact_path.stat().st_size != expected_size:
                raise ValueError(f"model-ready split size mismatch: {split_name}")
            if sha256_file(artifact_path) != artifact.get("sha256"):
                raise ValueError(f"model-ready split checksum mismatch: {split_name}")
    return manifest


def resolve_ready_store(
    *,
    cache_root: Path,
    dataset_name: str,
    packets_per_flow: int,
    selection_policy: str,
    field_names: Sequence[str],
    label_names: Sequence[str],
    config_path: Path,
    vocab_path: Path,
    use_port: bool,
    cache_policy: str = "require",
    split_paths: Mapping[str, Path] | None = None,
) -> Path:
    """Resolve a compatible ready cache, optionally building only what is missing."""

    policy = str(cache_policy).strip().lower()
    if policy not in {"require", "build_if_missing"}:
        raise ValueError(f"unsupported cache_policy: {cache_policy!r}")
    requested_fields = [str(field) for field in field_names]
    requested_labels = sorted(str(label) for label in label_names)
    requested_encoding = field_encoding_fingerprints(
        config_path=Path(config_path),
        vocab_path=Path(vocab_path),
        field_names=requested_fields,
        use_port=use_port,
    )

    def compatible(manifest: Mapping[str, Any], *, kind: str) -> bool:
        if manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
            return False
        if manifest.get("cache_kind") != kind:
            return False
        if str(manifest.get("dataset_name")) != str(dataset_name):
            return False
        if sorted(str(label) for label in manifest.get("label_to_id", {})) != requested_labels:
            return False
        if not set(requested_fields).issubset(set(manifest.get("field_names", []))):
            return False
        cached_encoding = manifest.get("field_encoding_fingerprints", {})
        return all(cached_encoding.get(field) == value for field, value in requested_encoding.items())

    ready_root = Path(cache_root) / dataset_name / "ready"
    ready_candidates: list[tuple[int, str, Path]] = []
    if ready_root.is_dir():
        for manifest_path in ready_root.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not compatible(manifest, kind="ready"):
                continue
            if int(manifest.get("packets_per_flow", -1)) != int(packets_per_flow):
                continue
            if str(manifest.get("packet_selection_policy")) != str(selection_policy):
                continue
            extra_fields = len(set(manifest["field_names"]) - set(requested_fields))
            ready_candidates.append((extra_fields, str(manifest["fingerprint"]), manifest_path.parent))
    if ready_candidates:
        return min(ready_candidates)[2]
    if policy == "require":
        raise FileNotFoundError(
            f"no compatible model-ready cache for dataset={dataset_name!r}, "
            f"K={packets_per_flow}, policy={selection_policy!r}"
        )

    canonical_root = Path(cache_root) / dataset_name / "canonical"
    canonical_candidates: list[tuple[int, str, Path]] = []
    if canonical_root.is_dir():
        for manifest_path in canonical_root.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if compatible(manifest, kind="canonical"):
                extra_fields = len(set(manifest["field_names"]) - set(requested_fields))
                canonical_candidates.append(
                    (extra_fields, str(manifest["fingerprint"]), manifest_path.parent)
                )
    if canonical_candidates:
        canonical_dir = min(canonical_candidates)[2]
    else:
        if split_paths is None:
            raise FileNotFoundError("canonical cache is missing and split_paths were not provided")
        canonical_dir = build_canonical_store(
            dataset_name=dataset_name,
            split_paths=split_paths,
            config_path=Path(config_path),
            vocab_path=Path(vocab_path),
            field_names=requested_fields,
            label_names=requested_labels,
            cache_root=Path(cache_root),
            use_port=use_port,
        )
    return build_ready_store(
        canonical_dir,
        packets_per_flow=packets_per_flow,
        selection_policy=selection_policy,
    )
