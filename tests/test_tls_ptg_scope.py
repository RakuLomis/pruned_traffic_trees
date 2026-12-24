from __future__ import annotations

from types import SimpleNamespace

import torch

import ngi_e2e_full_pipeline as e2e
import sparse_e2e_full_pipeline as sparse
import ssl_distill_comparison as ssl


def test_default_ptt_scope_excludes_every_x509_field() -> None:
    dropped = set(ssl.DEFAULT_DROP_FIELD_NAMES)

    assert set(ssl.TLS_X509_FIELD_NAMES).issubset(dropped)
    assert all(name.startswith("tls.x509") for name in ssl.TLS_X509_FIELD_NAMES)
    assert set(e2e.E2EConfig().drop_field_names) == dropped
    assert set(sparse.USER_SETTINGS["drop_field_names"]) == dropped


def test_default_ptt_scope_keeps_record_and_non_sni_handshake_fields() -> None:
    dropped = set(ssl.DEFAULT_DROP_FIELD_NAMES)

    assert not any(name.startswith("tls.record.") for name in dropped)
    assert dropped.intersection({"tls.handshake.type", "tls.handshake.length"}) == set()
    assert "tls.handshake.extensions_server_name" in dropped


def test_graph_signature_records_exactly_one_virtual_sink() -> None:
    dataset = SimpleNamespace(
        virtual_sink_name="__VIRTUAL_SINK__",
        expert_graphs={
            "tls_record": {
                "real_nodes": ["tls.record.length"],
                "all_nodes": ["__VIRTUAL_SINK__", "tls", "tls.record", "tls.record.length"],
                "edge_index": torch.tensor([[1, 2, 3], [0, 1, 2]], dtype=torch.long),
            }
        },
    )

    signature = ssl.dataset_graph_signature(dataset)

    assert len(signature["sha256"]) == 64
    assert signature["experts"]["tls_record"]["sink_count"] == 1
