from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from utils.data_loader import _preprocess_address
from utils.field_value_codec import canonicalize_csv_token


ENCODER_VERSION = "field-matrix-encoder-v1"


def canonicalize_categorical_series(field_name: str, values: pd.Series) -> pd.Series:
    """Apply the canonical token codec shared by CSV and matrix backends."""

    source = values.fillna("__OOV__").astype(str)
    mapping = {
        value: canonicalize_csv_token(field_name, value)
        for value in pd.unique(source)
    }
    return source.map(mapping).fillna("__OOV__")


def bin_port_from_hex(value: Any) -> int:
    if not pd.notna(value):
        return 0
    try:
        port = int(str(value).split(".")[0], 16)
    except (TypeError, ValueError):
        return 0
    if 1 <= port <= 1023:
        return 1
    if 1024 <= port <= 49151:
        return 2
    if port >= 49152:
        return 3
    return 0


def robust_hex_to_int(value: Any, *, maximum: int) -> int:
    if not pd.notna(value):
        return 0
    try:
        return min(int(str(value).split(".")[0], 16), int(maximum))
    except (TypeError, ValueError):
        return 0


def robust_timestamp_to_tsval(value: Any) -> int:
    if not pd.notna(value):
        return 0
    try:
        text = str(value).lower().replace("0x", "")
        if len(text) != 20 or not text.startswith("080a"):
            return 0
        return int(text[4:12], 16)
    except (TypeError, ValueError):
        return 0


def encode_field_series(
    *,
    field_name: str,
    values: pd.Series,
    field_config: Mapping[str, Any],
    vocab_maps: Mapping[str, Mapping[Any, int]],
    port_fields: set[str],
    decimal_fields: set[str],
    use_port: bool,
    torch_long_max: int,
    obfuscation_config: Optional[Mapping[str, Any]] = None,
) -> Optional[pd.Series]:
    """Encode one field with the exact semantics consumed by the PTT loader."""

    field_type = str(field_config["type"])
    if field_type in {"address_ipv4", "address_mac"}:
        return values.apply(lambda value: _preprocess_address(value, field_type))

    if field_type == "categorical":
        if field_name in port_fields and use_port:
            vocab = vocab_maps[field_name]
            binned = values.apply(bin_port_from_hex)
            return binned.map(vocab).fillna(0).astype(np.int32)
        if field_name not in vocab_maps:
            return None
        vocab = vocab_maps[field_name]
        oov_index = int(vocab.get("__OOV__", 0))
        canonical = canonicalize_categorical_series(field_name, values)
        return canonical.map(vocab).fillna(oov_index).astype(np.int32)

    if field_type != "numerical":
        return None

    if field_name in decimal_fields:
        return pd.to_numeric(values, errors="coerce").fillna(0).astype(np.int32)

    if field_name == "tcp.options.timestamp":
        encoded = values.apply(robust_timestamp_to_tsval).astype(np.float32)
        if obfuscation_config and obfuscation_config.get("iat_noise") is not None:
            encoded = encoded + np.random.normal(
                0,
                float(obfuscation_config["iat_noise"]),
                size=len(encoded),
            )
        return np.log1p(encoded).astype(np.float32)

    encoded = values.apply(
        lambda value: robust_hex_to_int(value, maximum=torch_long_max)
    ).astype(np.float32)
    if (
        obfuscation_config
        and field_name == "ip.len"
        and obfuscation_config.get("len_noise") is not None
    ):
        noise_level = float(obfuscation_config["len_noise"])
        encoded = encoded * (
            1
            + np.random.uniform(
                -noise_level,
                noise_level,
                size=len(encoded),
            )
        )
    encoded = np.clip(encoded, a_min=0.0, a_max=None)
    return np.log1p(encoded).astype(np.float32)
