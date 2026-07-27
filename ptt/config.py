from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable

import yaml


SECTION_ORDER = (
    "data",
    "model",
    "training",
    "compression",
    "sparse",
    "runtime",
    "artifacts",
    "evaluation",
)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML mapping and flatten the public sectioned format."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Configuration must be a YAML mapping: {config_path}")

    flat: Dict[str, Any] = {
        key: value for key, value in raw.items() if key not in SECTION_ORDER
    }
    for section in SECTION_ORDER:
        values = raw.get(section, {})
        if values is None:
            continue
        if not isinstance(values, dict):
            raise TypeError(f"Configuration section '{section}' must be a mapping")
        overlap = flat.keys() & values.keys()
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Duplicate configuration keys in '{section}': {names}")
        flat.update(values)
    return flat


def apply_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply repeatable KEY=YAML_VALUE command-line overrides."""
    result = dict(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must use KEY=VALUE syntax: {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Override key cannot be empty: {item!r}")
        result[key] = yaml.safe_load(raw_value)
    return result
