from __future__ import annotations

import math
import re
from typing import Any


CODEC_VERSION = "field-value-codec-v1"
MULTI_VALUE_SEPARATOR = "|"

_HEX_TOKEN = re.compile(r"^(?:0x)?[0-9a-f]+$", re.IGNORECASE)
_DECIMAL_TOKEN = re.compile(r"^[0-9]+$")

# These categorical fields carry text rather than hexadecimal protocol values.
# Keeping the exception list here gives vocabulary generation and the loader one
# shared decision instead of two independent heuristics.
TEXT_CATEGORICAL_FIELDS = frozenset(
    {
        "tls.handshake.extensions_server_name",
        "tls.handshake.extensions_alpn_str",
        "tls.x509af.algorithm.id",
        "tls.x509if.oid",
        "tls.x509sat.printableString",
    }
)


class FieldValueError(ValueError):
    """Raised when a field value cannot satisfy the declared encoding."""


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if text.casefold() in {"", "nan", "none", "null", "<nan>"}:
        return None
    return text


def _canonical_hex_token(value: str) -> str:
    token = value.strip().lower()
    if not _HEX_TOKEN.fullmatch(token):
        raise FieldValueError(f"not a hexadecimal token: {value!r}")
    return format(int(token, 16), "x")


def canonicalize_csv_token(field_name: str, value: Any) -> str | None:
    """Canonicalize a value already stored in a model CSV.

    Model CSV integers are hexadecimal by contract.  In particular, ``303``
    means TLS version ``0x0303`` and must never be reinterpreted as decimal 303.
    """

    text = _text(value)
    if text is None:
        return None
    if text == "__OOV__":
        return text
    if field_name in TEXT_CATEGORICAL_FIELDS:
        return text.casefold()
    parts = text.split(MULTI_VALUE_SEPARATOR)
    try:
        return MULTI_VALUE_SEPARATOR.join(_canonical_hex_token(part) for part in parts)
    except FieldValueError:
        # Non-protocol categorical strings remain stable text.  Strict field
        # legality is enforced by the dataset auditor using the field contract.
        return text.casefold().replace("0x", "")


def canonicalize_source_value(
    value: Any,
    *,
    field_type: str,
    source_format: str = "auto",
    separator: str = MULTI_VALUE_SEPARATOR,
) -> str | None:
    """Convert an extractor/source value into canonical CSV representation."""

    text = _text(value)
    if text is None:
        return None
    if field_type in {"string", "epoch_decimal"}:
        return text if field_type == "epoch_decimal" else text.casefold()
    if field_type == "mac_address":
        return text.casefold().replace(":", "").replace("-", "")
    if field_type == "hex_bytes":
        return text.casefold().replace("0x", "").replace(":", "").replace(" ", "")
    if field_type in {"ipv4_address", "ipv6_address"}:
        # Address conversion remains in the extractor because it requires the
        # address family.  This branch only preserves an already packed value.
        return text.casefold().replace("0x", "")

    is_multi = field_type == "multi_hex_integer"
    if field_type not in {"hex_integer", "decimal_integer", "multi_hex_integer"}:
        raise FieldValueError(f"unsupported field type: {field_type}")
    parts = text.split(separator) if is_multi else [text.split(separator, 1)[0]]
    normalized: list[str] = []
    for part in parts:
        token = part.strip().casefold()
        if not token:
            continue
        effective_format = source_format
        if effective_format == "auto":
            effective_format = "hex" if token.startswith("0x") else "decimal"
        if effective_format in {"hex", "canonical_hex"}:
            normalized.append(_canonical_hex_token(token))
        elif effective_format == "decimal":
            if not _DECIMAL_TOKEN.fullmatch(token):
                raise FieldValueError(f"not a decimal token: {part!r}")
            normalized.append(format(int(token, 10), "x"))
        else:
            raise FieldValueError(f"unsupported source format: {source_format}")
    return separator.join(normalized) if normalized else None


def is_canonical_csv_token(field_name: str, value: Any) -> bool:
    text = _text(value)
    if text is None:
        return True
    return canonicalize_csv_token(field_name, text) == text
