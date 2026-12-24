from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuicLongHeader:
    version: int
    packet_type: int | None
    destination_connection_id_length: int
    source_connection_id_length: int
    version_negotiation: bool


def parse_quic_long_header(data: bytes) -> QuicLongHeader | None:
    if len(data) < 7:
        return None
    first = data[0]
    if not first & 0x80 or not first & 0x40:
        return None
    version = int.from_bytes(data[1:5], "big")
    offset = 5
    dcid_length = data[offset]
    offset += 1
    if dcid_length > 20 or offset + dcid_length + 1 > len(data):
        return None
    offset += dcid_length
    scid_length = data[offset]
    offset += 1
    if scid_length > 20 or offset + scid_length > len(data):
        return None
    return QuicLongHeader(
        version=version,
        packet_type=None if version == 0 else (first >> 4) & 0x03,
        destination_connection_id_length=dcid_length,
        source_connection_id_length=scid_length,
        version_negotiation=version == 0,
    )
