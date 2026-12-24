from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def extraction_fingerprint(
    pcap_path: Path,
    *,
    contract_fingerprint: str,
    engine: str,
    engine_version: str,
    config: Mapping[str, Any],
) -> str:
    payload = {
        "pcap_sha256": sha256_file(pcap_path),
        "contract_fingerprint": contract_fingerprint,
        "engine": engine,
        "engine_version": engine_version,
        "config": config,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_completion(path: Path, payload: Mapping[str, Any]) -> None:
    if payload.get("status") != "COMPLETED" or not payload.get("fingerprint"):
        raise ValueError("completion payload requires COMPLETED status and fingerprint")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_valid_completion(path: Path, expected_fingerprint: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "COMPLETED":
        return None
    if payload.get("fingerprint") != expected_fingerprint:
        return None
    return payload
