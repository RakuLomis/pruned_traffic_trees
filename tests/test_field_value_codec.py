from __future__ import annotations

import pytest

from utils.field_value_codec import (
    FieldValueError,
    canonicalize_csv_token,
    canonicalize_source_value,
    is_canonical_csv_token,
)


def test_canonical_csv_hex_is_not_reinterpreted_as_decimal() -> None:
    assert canonicalize_csv_token("tls.handshake.version", "303") == "303"
    assert canonicalize_csv_token("tls.handshake.version", "0303") == "303"
    assert canonicalize_csv_token("tls.handshake.version", "0x0303") == "303"
    assert canonicalize_csv_token("tls.handshake.ciphersuite", "1301|0013") == "1301|13"


def test_source_format_is_explicit_at_extractor_boundary() -> None:
    assert canonicalize_source_value("771", field_type="hex_integer", source_format="decimal") == "303"
    assert canonicalize_source_value("0x0303", field_type="hex_integer", source_format="auto") == "303"
    assert canonicalize_source_value("0303", field_type="hex_integer", source_format="hex") == "303"
    with pytest.raises(FieldValueError):
        canonicalize_source_value("7f16", field_type="hex_integer", source_format="decimal")


def test_text_and_multi_value_rules_are_stable() -> None:
    assert canonicalize_csv_token("tls.handshake.extensions_alpn_str", " H2 ") == "h2"
    assert canonicalize_source_value(
        "0x1301,0x0013".replace(",", "|"),
        field_type="multi_hex_integer",
        source_format="hex",
    ) == "1301|13"


@pytest.mark.parametrize("value", ["303", "1301|13", None, ""])
def test_canonicalization_is_idempotent(value) -> None:
    once = canonicalize_csv_token("tls.handshake.version", value)
    assert canonicalize_csv_token("tls.handshake.version", once) == once


def test_canonical_token_detection_rejects_leading_zero_form() -> None:
    assert is_canonical_csv_token("tls.handshake.version", "303") is True
    assert is_canonical_csv_token("tls.handshake.version", "0303") is False
