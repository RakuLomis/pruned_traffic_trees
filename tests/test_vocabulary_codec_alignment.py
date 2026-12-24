from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from utils.data_loader_ptga_le import canonicalize_categorical_series
from utils.dataframe_tools import generate_vocabulary_memory_optimized


def test_train_vocabulary_and_loader_share_canonical_tokens(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    vocab_path = tmp_path / "vocab.yaml"
    pd.DataFrame(
        {
            "tls.handshake.version": ["303", "0303", "0x0303", None],
            "tls.handshake.ciphersuite": ["1301|0013", "0x1301|0x0013", None, "1302"],
        }
    ).to_csv(csv_path, index=False)

    generate_vocabulary_memory_optimized(
        str(csv_path),
        ["tls.handshake.version", "tls.handshake.ciphersuite"],
        str(vocab_path),
        chunk_size=2,
    )
    vocab = yaml.safe_load(vocab_path.read_text(encoding="utf-8"))

    versions = canonicalize_categorical_series(
        "tls.handshake.version", pd.Series(["303", "0303", "0x0303"])
    )
    suites = canonicalize_categorical_series(
        "tls.handshake.ciphersuite", pd.Series(["1301|0013", "0x1301|0x0013"])
    )
    assert set(versions) == {"303"}
    assert set(suites) == {"1301|13"}
    assert all(vocab["tls.handshake.version"][value] != 0 for value in versions)
    assert all(vocab["tls.handshake.ciphersuite"][value] != 0 for value in suites)


def test_unknown_test_token_maps_to_oov_only_after_canonicalization(tmp_path: Path) -> None:
    values = canonicalize_categorical_series(
        "tls.handshake.ciphersuite", pd.Series(["0x1301", "0x9999", None])
    )
    vocab = {"1301": 1, "__OOV__": 0}

    encoded = values.map(vocab).fillna(vocab["__OOV__"]).astype("int32").tolist()

    assert encoded == [1, 0, 0]
