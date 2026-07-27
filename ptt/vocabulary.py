from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import yaml

from utils.dataframe_tools import generate_vocabulary_memory_optimized


EXCLUDED_CATEGORICAL_FIELDS = {
    "eth.dst",
    "eth.src",
    "ip.src",
    "ip.dst",
    "tcp.reassembled_segments",
}


def categorical_fields_from_config(config_path: str | Path) -> list[str]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    fields = config.get("field_embedding_config", {})
    if not isinstance(fields, dict):
        raise TypeError("field_embedding_config must be a mapping")
    return [
        name
        for name, definition in fields.items()
        if isinstance(definition, dict)
        and definition.get("type") == "categorical"
        and name not in EXCLUDED_CATEGORICAL_FIELDS
    ]


def build_vocabulary(
    train_csv: str | Path,
    field_config: str | Path,
    output_path: str | Path,
    excluded_fields: Iterable[str] = (),
) -> None:
    fields = categorical_fields_from_config(field_config)
    excluded = set(excluded_fields)
    selected = [name for name in fields if name not in excluded]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_vocabulary_memory_optimized(str(train_csv), selected, str(output))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build categorical vocabularies from a PTT training split.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--field-config", default="configs/fields_embedding.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_vocabulary(args.train_csv, args.field_config, args.output, args.exclude)


if __name__ == "__main__":
    main()
