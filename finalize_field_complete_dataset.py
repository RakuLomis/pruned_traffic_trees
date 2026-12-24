from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from utils.dataframe_tools import generate_vocabulary_memory_optimized
from utils.dataset_quality import audit_split_dataset, write_audit_report
from utils.dataset_quality import sha256_file


TRANSIENT_MODEL_FIELDS = {"tcp.stream"}
VOCAB_EXCLUDED_FIELDS = {
    "eth.dst",
    "eth.src",
    "ip.src",
    "ip.dst",
    "tcp.reassembled_segments",
}


def _nonempty_counts(path: Path, fields: list[str], chunksize: int) -> tuple[int, dict[str, int]]:
    counts = {field: 0 for field in fields}
    rows = 0
    for chunk in pd.read_csv(path, dtype=str, usecols=fields, chunksize=chunksize):
        rows += len(chunk)
        for field in fields:
            values = chunk[field]
            counts[field] += int((values.notna() & values.astype(str).str.strip().ne("")).sum())
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate train-only vocabularies and audit a field-complete split."
    )
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("Data/fields_embedding_configs_v1.yaml"))
    parser.add_argument("--vocab-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("Data/pcap_field_contract_tls_core_v3.yaml"),
    )
    parser.add_argument("--max-tls-oov-rate", type=float, default=0.05)
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    files = {
        "train": args.split_dir / "train_set.csv",
        "validation": args.split_dir / "validation_set.csv",
        "test": args.split_dir / "test_set.csv",
    }
    missing_files = [str(path) for path in files.values() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"missing split files: {missing_files}")

    model_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["field_embedding_config"]
    model_fields = list(model_config)
    headers = {
        name: list(pd.read_csv(path, nrows=0).columns) for name, path in files.items()
    }
    train_header = headers["train"]
    categorical_fields = [
        field
        for field, spec in model_config.items()
        if spec.get("type") == "categorical"
        and field not in VOCAB_EXCLUDED_FIELDS
        and field in train_header
    ]
    args.vocab_output.parent.mkdir(parents=True, exist_ok=True)
    generate_vocabulary_memory_optimized(
        str(files["train"]),
        categorical_fields,
        str(args.vocab_output),
        chunk_size=args.chunksize,
    )
    payload = audit_split_dataset(
        args.split_dir,
        config_path=args.config,
        vocab_path=args.vocab_output,
        contract_path=args.contract,
        chunksize=args.chunksize,
        max_tls_oov_rate=args.max_tls_oov_rate,
    )
    write_audit_report(payload, args.audit_output)
    manifest_output = args.manifest_output or args.audit_output.with_name(
        args.audit_output.stem.replace("_data_quality_audit", "_split_manifest") + ".json"
    )
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": args.split_dir.name,
        "all_gates_pass": payload["all_gates_pass"],
        "gates": payload["gates"],
        "artifacts": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for name, path in {
                "train": files["train"],
                "validation": files["validation"],
                "test": files["test"],
                "vocabulary": args.vocab_output,
                "audit": args.audit_output,
                "contract": args.contract,
                "model_config": args.config,
            }.items()
        },
    }
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "audit": str(args.audit_output),
                "manifest": str(manifest_output),
                "gates": payload["gates"],
            },
            ensure_ascii=False,
        )
    )
    if not payload["all_gates_pass"]:
        raise RuntimeError("field-complete dataset audit failed")


if __name__ == "__main__":
    main()
