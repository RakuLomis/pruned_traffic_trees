from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TLS_CONTENT_TYPES = {20, 21, 22, 23, 24}
TLS_VERSIONS = {0x0300, 0x0301, 0x0302, 0x0303, 0x0304}


@dataclass(frozen=True)
class TLSHandshake:
    handshake_type: int
    length: int
    fields: tuple[tuple[str, Any], ...] = ()

    def field_values(self) -> dict[str, Any]:
        return dict(self.fields)


@dataclass(frozen=True)
class TLSRecord:
    content_type: int
    version: int
    length: int
    handshakes: tuple[TLSHandshake, ...] = ()


def looks_like_tls_record(data: bytes) -> bool:
    if len(data) < 5:
        return False
    content_type = data[0]
    version = int.from_bytes(data[1:3], "big")
    length = int.from_bytes(data[3:5], "big")
    return content_type in TLS_CONTENT_TYPES and version in TLS_VERSIONS and 0 < length <= 18432


def _read_u8(data: bytes, offset: int) -> tuple[int, int] | None:
    if offset + 1 > len(data):
        return None
    return data[offset], offset + 1


def _read_u16(data: bytes, offset: int) -> tuple[int, int] | None:
    if offset + 2 > len(data):
        return None
    return int.from_bytes(data[offset : offset + 2], "big"), offset + 2


def _parse_extensions(data: bytes) -> dict[str, Any] | None:
    fields: dict[str, Any] = {}
    offset = 0
    extension_types: list[int] = []
    extension_lengths: list[int] = []
    signature_algorithms: list[int] = []
    alpn_values: list[str] = []
    while offset < len(data):
        header = _read_u16(data, offset)
        if header is None:
            return None
        extension_type, offset = header
        length_value = _read_u16(data, offset)
        if length_value is None:
            return None
        extension_length, offset = length_value
        end = offset + extension_length
        if end > len(data):
            return None
        payload = data[offset:end]
        offset = end
        extension_types.append(extension_type)
        extension_lengths.append(extension_length)

        if extension_type == 0 and len(payload) >= 2:
            list_length = int.from_bytes(payload[:2], "big")
            if list_length != len(payload) - 2:
                return None
            fields["tls.handshake.extensions_server_name_list_len"] = list_length
            if list_length:
                if len(payload) < 5:
                    return None
                name_type = payload[2]
                name_length = int.from_bytes(payload[3:5], "big")
                if 5 + name_length > len(payload):
                    return None
                fields["tls.handshake.extensions_server_name_type"] = name_type
                fields["tls.handshake.extensions_server_name_len"] = name_length
        elif extension_type == 13 and len(payload) >= 2:
            vector_length = int.from_bytes(payload[:2], "big")
            if vector_length != len(payload) - 2 or vector_length % 2:
                return None
            fields["tls.handshake.sig_hash_alg_len"] = vector_length
            signature_algorithms.extend(
                int.from_bytes(payload[index : index + 2], "big")
                for index in range(2, len(payload), 2)
            )
        elif extension_type == 16 and len(payload) >= 2:
            vector_length = int.from_bytes(payload[:2], "big")
            if vector_length != len(payload) - 2:
                return None
            index = 2
            while index < len(payload):
                name_length = payload[index]
                index += 1
                if index + name_length > len(payload):
                    return None
                alpn_values.append(payload[index : index + name_length].decode("ascii", "replace"))
                index += name_length

    fields["tls.handshake.extension.type"] = tuple(extension_types)
    fields["tls.handshake.extension.len"] = tuple(extension_lengths)
    if signature_algorithms:
        fields["tls.handshake.sig_hash_alg"] = tuple(signature_algorithms)
    if alpn_values:
        fields["tls.handshake.extensions_alpn_str"] = "|".join(alpn_values)
    return fields


def _parse_handshake_fields(handshake_type: int, body: bytes) -> dict[str, Any] | None:
    if handshake_type not in {1, 2}:
        return {}
    if len(body) < 35:
        return None
    fields: dict[str, Any] = {
        "tls.handshake.version": int.from_bytes(body[0:2], "big"),
        "tls.handshake.random_time": int.from_bytes(body[2:6], "big"),
    }
    offset = 34
    session = _read_u8(body, offset)
    if session is None:
        return None
    session_length, offset = session
    if session_length > 32 or offset + session_length > len(body):
        return None
    fields["tls.handshake.session_id_length"] = session_length
    offset += session_length

    if handshake_type == 1:
        cipher_length_value = _read_u16(body, offset)
        if cipher_length_value is None:
            return None
        cipher_length, offset = cipher_length_value
        if cipher_length < 2 or cipher_length % 2 or offset + cipher_length > len(body):
            return None
        fields["tls.handshake.cipher_suites_length"] = cipher_length
        fields["tls.handshake.ciphersuite"] = tuple(
            int.from_bytes(body[index : index + 2], "big")
            for index in range(offset, offset + cipher_length, 2)
        )
        offset += cipher_length
        compression_value = _read_u8(body, offset)
        if compression_value is None:
            return None
        compression_length, offset = compression_value
        if compression_length < 1 or offset + compression_length > len(body):
            return None
        fields["tls.handshake.comp_methods_length"] = compression_length
        fields["tls.handshake.comp_method"] = tuple(body[offset : offset + compression_length])
        offset += compression_length
    else:
        if offset + 3 > len(body):
            return None
        fields["tls.handshake.ciphersuite"] = (
            int.from_bytes(body[offset : offset + 2], "big"),
        )
        offset += 2
        fields["tls.handshake.comp_method"] = (body[offset],)
        offset += 1

    if offset == len(body):
        fields["tls.handshake.extensions_length"] = 0
        return fields
    extension_length_value = _read_u16(body, offset)
    if extension_length_value is None:
        return None
    extension_length, offset = extension_length_value
    if offset + extension_length != len(body):
        return None
    fields["tls.handshake.extensions_length"] = extension_length
    extension_fields = _parse_extensions(body[offset:])
    if extension_fields is None:
        return None
    fields.update(extension_fields)
    return fields


class TLSStreamParser:
    def __init__(self, *, max_buffer_bytes: int = 1_048_576) -> None:
        if max_buffer_bytes < 5:
            raise ValueError("max_buffer_bytes must be at least 5")
        self.max_buffer_bytes = max_buffer_bytes
        self.buffer = bytearray()
        self.handshake_buffer = bytearray()
        self.malformed = False
        self.truncated = False

    def feed(self, data: bytes) -> list[TLSRecord]:
        if not data or self.malformed or self.truncated:
            return []
        self.buffer.extend(data)
        if len(self.buffer) > self.max_buffer_bytes:
            self.buffer.clear()
            self.truncated = True
            return []
        records: list[TLSRecord] = []
        while len(self.buffer) >= 5:
            if not looks_like_tls_record(self.buffer):
                self.buffer.clear()
                self.malformed = True
                break
            content_type = self.buffer[0]
            version = int.from_bytes(self.buffer[1:3], "big")
            length = int.from_bytes(self.buffer[3:5], "big")
            total = 5 + length
            if len(self.buffer) < total:
                break
            payload = bytes(self.buffer[5:total])
            del self.buffer[:total]
            handshakes: list[TLSHandshake] = []
            if content_type == 22:
                self.handshake_buffer.extend(payload)
                if len(self.handshake_buffer) > self.max_buffer_bytes:
                    self.handshake_buffer.clear()
                    self.truncated = True
                    break
                while len(self.handshake_buffer) >= 4:
                    handshake_type = self.handshake_buffer[0]
                    handshake_length = int.from_bytes(self.handshake_buffer[1:4], "big")
                    total_handshake = 4 + handshake_length
                    if total_handshake > self.max_buffer_bytes:
                        self.handshake_buffer.clear()
                        self.malformed = True
                        break
                    if len(self.handshake_buffer) < total_handshake:
                        break
                    body = bytes(self.handshake_buffer[4:total_handshake])
                    del self.handshake_buffer[:total_handshake]
                    fields = _parse_handshake_fields(handshake_type, body)
                    if fields is None:
                        self.malformed = True
                        self.handshake_buffer.clear()
                        handshakes.append(TLSHandshake(handshake_type, handshake_length))
                        break
                    handshakes.append(
                        TLSHandshake(handshake_type, handshake_length, tuple(fields.items()))
                    )
            records.append(TLSRecord(content_type, version, length, tuple(handshakes)))
        return records
