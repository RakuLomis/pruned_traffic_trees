from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


ALLOWED_FIELD_TYPES = {
    "hex_integer",
    "decimal_integer",
    "epoch_decimal",
    "mac_address",
    "ipv4_address",
    "ipv6_address",
    "string",
    "hex_bytes",
    "multi_hex_integer",
}
ALLOWED_SUPPORT = {"exact", "derived", "stateful", "unsupported"}
REQUIRED_STATUSES = {"absent", "not_applicable", "malformed", "unsupported"}


@dataclass(frozen=True)
class FieldSpec:
    name: str
    position: int
    field_type: str
    encoding: str
    status_values: Mapping[str, str | None]
    engine_support: Mapping[str, str]
    engine_sources: Mapping[str, str]
    engine_source_formats: Mapping[str, str]
    constraints: Mapping[str, Any]


@dataclass(frozen=True)
class FieldContract:
    schema_version: int
    fields: tuple[FieldSpec, ...]
    engines: tuple[str, ...]
    fingerprint: str
    inventory_id: str | None = None
    codec_version: str | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def field(self, name: str) -> FieldSpec:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(name)


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return value


def _expand_engine_capabilities(
    columns: list[str],
    raw_capabilities: Mapping[str, Any],
) -> tuple[tuple[str, ...], dict[str, dict[str, str]]]:
    engines: list[str] = []
    support_by_field: dict[str, dict[str, str]] = {name: {} for name in columns}
    known = set(columns)
    for raw_engine, raw_rules in raw_capabilities.items():
        engine = str(raw_engine)
        engines.append(engine)
        rules = _require_mapping(raw_rules, f"capabilities.{engine}")
        default = str(rules.get("default", "unsupported"))
        if default not in ALLOWED_SUPPORT:
            raise ValueError(f"invalid default support for engine {engine}: {default}")
        assigned = {name: default for name in columns}
        explicitly_seen: set[str] = set()
        for support in ALLOWED_SUPPORT:
            values = rules.get(support, [])
            if not isinstance(values, list):
                raise ValueError(f"capabilities.{engine}.{support} must be a list")
            for raw_name in values:
                name = str(raw_name)
                if name not in known:
                    raise ValueError(f"unknown field in capabilities.{engine}.{support}: {name}")
                if name in explicitly_seen:
                    raise ValueError(f"field has multiple explicit support classes for {engine}: {name}")
                explicitly_seen.add(name)
                assigned[name] = support
        for name, support in assigned.items():
            support_by_field[name][engine] = support
    if not engines:
        raise ValueError("at least one engine capability must be defined")
    return tuple(engines), support_by_field


def load_field_contract(path: Path | str) -> FieldContract:
    contract_path = Path(path)
    with contract_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream) or {}
    root = _require_mapping(payload, "contract root")
    schema_version = root.get("schema_version")
    if not isinstance(schema_version, int) or schema_version < 1:
        raise ValueError("schema_version must be a positive integer")

    raw_columns = root.get("columns")
    if not isinstance(raw_columns, list) or not raw_columns:
        raise ValueError("columns must be a non-empty list")
    columns = [str(name) for name in raw_columns]
    if len(columns) != len(set(columns)):
        raise ValueError("columns contains duplicate field names")

    types = _require_mapping(root.get("types", {}), "types")
    default_type = str(types.get("default", "hex_integer"))
    if default_type not in ALLOWED_FIELD_TYPES:
        raise ValueError(f"unknown default field type: {default_type}")
    overrides = _require_mapping(types.get("overrides", {}), "types.overrides")
    unknown_type_fields = set(map(str, overrides)) - set(columns)
    if unknown_type_fields:
        raise ValueError(f"type overrides contain unknown fields: {sorted(unknown_type_fields)}")
    field_types: dict[str, str] = {}
    for name in columns:
        field_type = str(overrides.get(name, default_type))
        if field_type not in ALLOWED_FIELD_TYPES:
            raise ValueError(f"unknown field type for {name}: {field_type}")
        field_types[name] = field_type

    encoding = str(root.get("encoding", "raw_hex"))
    status_values = _require_mapping(root.get("csv_status_values"), "csv_status_values")
    missing_statuses = REQUIRED_STATUSES - set(map(str, status_values))
    if missing_statuses:
        raise ValueError(f"csv_status_values missing statuses: {sorted(missing_statuses)}")

    capabilities = _require_mapping(root.get("capabilities"), "capabilities")
    engines, support_by_field = _expand_engine_capabilities(columns, capabilities)

    raw_sources = _require_mapping(root.get("engine_sources", {}), "engine_sources")
    source_by_field: dict[str, dict[str, str]] = {name: {} for name in columns}
    for raw_engine, values in raw_sources.items():
        engine = str(raw_engine)
        if engine not in engines:
            raise ValueError(f"engine_sources refers to unknown engine: {engine}")
        mappings = _require_mapping(values, f"engine_sources.{engine}")
        for raw_name, raw_source in mappings.items():
            name = str(raw_name)
            if name not in source_by_field:
                raise ValueError(f"engine source refers to unknown field: {name}")
            source_by_field[name][engine] = str(raw_source)

    raw_source_formats = _require_mapping(root.get("source_formats", {}), "source_formats")
    source_format_by_field: dict[str, dict[str, str]] = {name: {} for name in columns}
    allowed_source_formats = {"auto", "decimal", "hex", "canonical_hex"}
    for raw_engine, raw_rules in raw_source_formats.items():
        engine = str(raw_engine)
        if engine not in engines:
            raise ValueError(f"source_formats refers to unknown engine: {engine}")
        rules = _require_mapping(raw_rules, f"source_formats.{engine}")
        default_format = str(rules.get("default", "auto"))
        if default_format not in allowed_source_formats:
            raise ValueError(f"invalid source format for {engine}: {default_format}")
        overrides = _require_mapping(rules.get("overrides", {}), f"source_formats.{engine}.overrides")
        unknown_fields = set(map(str, overrides)) - set(columns)
        if unknown_fields:
            raise ValueError(
                f"source format overrides contain unknown fields: {sorted(unknown_fields)}"
            )
        for name in columns:
            value = str(overrides.get(name, default_format))
            if value not in allowed_source_formats:
                raise ValueError(f"invalid source format for {engine}.{name}: {value}")
            source_format_by_field[name][engine] = value

    raw_constraints = _require_mapping(root.get("constraints", {}), "constraints")
    unknown_constraint_fields = set(map(str, raw_constraints)) - set(columns)
    if unknown_constraint_fields:
        raise ValueError(
            f"constraints contain unknown fields: {sorted(unknown_constraint_fields)}"
        )
    constraints_by_field: dict[str, dict[str, Any]] = {}
    for name in columns:
        values = dict(_require_mapping(raw_constraints.get(name, {}), f"constraints.{name}"))
        allowed_keys = {"allowed_values", "min", "max", "multiple_of"}
        unknown_keys = set(values) - allowed_keys
        if unknown_keys:
            raise ValueError(f"unknown constraints for {name}: {sorted(unknown_keys)}")
        if "allowed_values" in values:
            if not isinstance(values["allowed_values"], list):
                raise ValueError(f"constraints.{name}.allowed_values must be a list")
            values["allowed_values"] = [str(value).casefold() for value in values["allowed_values"]]
        for key in ("min", "max", "multiple_of"):
            if key in values and (not isinstance(values[key], int) or values[key] < 0):
                raise ValueError(f"constraints.{name}.{key} must be a non-negative integer")
        constraints_by_field[name] = values

    normalized = {
        "schema_version": schema_version,
        "inventory_id": root.get("inventory_id"),
        "codec_version": root.get("codec_version"),
        "encoding": encoding,
        "status_values": {str(k): v for k, v in sorted(status_values.items())},
        "fields": [
            {
                "name": name,
                "position": position,
                "type": field_types[name],
                "support": support_by_field[name],
                "sources": source_by_field[name],
                "source_formats": source_format_by_field[name],
                "constraints": constraints_by_field[name],
            }
            for position, name in enumerate(columns)
        ],
    }
    canonical = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    frozen_status = {str(k): v for k, v in status_values.items()}
    fields = tuple(
        FieldSpec(
            name=name,
            position=position,
            field_type=field_types[name],
            encoding=encoding,
            status_values=frozen_status,
            engine_support=support_by_field[name],
            engine_sources=source_by_field[name],
            engine_source_formats=source_format_by_field[name],
            constraints=constraints_by_field[name],
        )
        for position, name in enumerate(columns)
    )
    return FieldContract(
        schema_version=schema_version,
        inventory_id=str(root["inventory_id"]) if root.get("inventory_id") else None,
        codec_version=str(root["codec_version"]) if root.get("codec_version") else None,
        fields=fields,
        engines=engines,
        fingerprint=fingerprint,
    )


def validate_canonical_field_value(field: FieldSpec, value: str | None) -> bool:
    """Return whether a non-empty canonical value satisfies field constraints."""

    if value in (None, ""):
        return True
    constraints = field.constraints
    if not constraints:
        return True
    parts = str(value).split("|") if field.field_type == "multi_hex_integer" else [str(value)]
    allowed_values = constraints.get("allowed_values")
    if allowed_values is not None and any(part.casefold() not in allowed_values for part in parts):
        return False
    if field.field_type not in {"hex_integer", "multi_hex_integer", "decimal_integer"}:
        return True
    try:
        base = 10 if field.field_type == "decimal_integer" else 16
        numbers = [int(part, base) for part in parts]
    except ValueError:
        return False
    minimum = constraints.get("min")
    maximum = constraints.get("max")
    multiple_of = constraints.get("multiple_of")
    if minimum is not None and any(number < minimum for number in numbers):
        return False
    if maximum is not None and any(number > maximum for number in numbers):
        return False
    if multiple_of not in (None, 0) and any(number % multiple_of for number in numbers):
        return False
    return True
