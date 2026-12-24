from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Iterator

from scapy.all import Ether, IP, IPv6, PcapReader, Raw, RawPcapReader, TCP, UDP  # type: ignore

from utils.pcap_extract.base import (
    FieldStatus,
    InputUnreadableError,
    InspectionResult,
    MalformedCaptureError,
    PacketRow,
    UnsupportedCaptureError,
)
from utils.pcap_extract.flow_key import FlowKey
from utils.pcap_extract.flow_tracker import BoundedFlowTracker
from utils.pcap_extract.quic_parser import parse_quic_long_header
from utils.pcap_extract.schema import FieldContract, validate_canonical_field_value
from utils.pcap_extract.tcp_options import parse_tcp_options
from utils.pcap_extract.tls_parser import TLSStreamParser, looks_like_tls_record


def _hex(value) -> str:
    return format(int(value or 0), "x")


def _timestamp(value) -> str:
    decimal = Decimal(str(value or 0))
    return f"{decimal:.9f}"


class NativePacketExtractor:
    name = "native"
    version = "native-v3"

    def __init__(self, contract: FieldContract) -> None:
        if self.name not in contract.engines:
            raise ValueError("contract does not define native capabilities")
        self.contract = contract

    def inspect(self, pcap_path: Path) -> InspectionResult:
        path = Path(pcap_path)
        if not path.is_file():
            return InspectionResult(path, False, reason_codes=(InputUnreadableError.reason_code,))
        try:
            with path.open("rb") as stream:
                magic = stream.read(4)
        except OSError:
            return InspectionResult(path, False, reason_codes=(InputUnreadableError.reason_code,))
        formats = {
            b"\xd4\xc3\xb2\xa1": "pcap",
            b"\xa1\xb2\xc3\xd4": "pcap",
            b"\x4d\x3c\xb2\xa1": "pcap-ns",
            b"\xa1\xb2\x3c\x4d": "pcap-ns",
            b"\x0a\x0d\x0d\x0a": "pcapng",
        }
        capture_format = formats.get(magic)
        return InspectionResult(
            path,
            capture_format is not None,
            capture_format=capture_format,
            reason_codes=() if capture_format else ("unsupported_capture",),
        )

    def _initial_statuses(self) -> dict[str, FieldStatus]:
        return {
            field.name: (
                FieldStatus.UNSUPPORTED
                if field.engine_support[self.name] == "unsupported"
                else FieldStatus.ABSENT
            )
            for field in self.contract.fields
        }

    def _row(
        self,
        packet,
        frame_number: int,
        label: str,
        tracker: BoundedFlowTracker,
        tls_parsers: dict[tuple[str, str], TLSStreamParser],
    ) -> PacketRow:
        if packet.haslayer(IPv6):
            raise UnsupportedCaptureError("native_ipv6_schema_unsupported")
        if packet.haslayer(IP):
            inspected_ip = packet[IP]
            if int(inspected_ip.frag) != 0 or bool(int(inspected_ip.flags) & 1):
                raise UnsupportedCaptureError("native_ipv4_fragment_unsupported")
        values: dict[str, str | None] = {
            "frame.number": _hex(frame_number),
            "frame.time_epoch": _timestamp(getattr(packet, "time", 0)),
            "frame.len": _hex(len(packet)),
            "label": label,
        }
        statuses = self._initial_statuses()

        if packet.haslayer(Ether):
            eth = packet[Ether]
            src = str(eth.src).lower()
            dst = str(eth.dst).lower()
            src_first = int(src.split(":")[0], 16)
            dst_first = int(dst.split(":")[0], 16)
            values.update(
                {
                    "eth.src": src.replace(":", ""),
                    "eth.dst": dst.replace(":", ""),
                    "eth.type": _hex(eth.type),
                    "eth.src.ig": _hex(src_first & 1),
                    "eth.src.lg": _hex((src_first >> 1) & 1),
                    "eth.dst.ig": _hex(dst_first & 1),
                    "eth.dst.lg": _hex((dst_first >> 1) & 1),
                }
            )

        l4_payload = b""
        ip_values: tuple[int, int, str, str] | None = None
        if packet.haslayer(IP):
            ip = packet[IP]
            flags = int(ip.flags)
            tos = int(ip.tos)
            values.update(
                {
                    "ip.version": _hex(ip.version),
                    "ip.hdr_len": _hex(int(ip.ihl or 0) * 4),
                    "ip.dsfield": _hex(tos),
                    "ip.dsfield.dscp": _hex((tos >> 2) & 0x3F),
                    "ip.dsfield.ecn": _hex(tos & 3),
                    "ip.len": _hex(ip.len),
                    "ip.id": _hex(ip.id),
                    "ip.flags": _hex(flags),
                    "ip.flags.rb": _hex((flags >> 2) & 1),
                    "ip.flags.df": _hex((flags >> 1) & 1),
                    "ip.flags.mf": _hex(flags & 1),
                    "ip.frag_offset": _hex(ip.frag),
                    "ip.ttl": _hex(ip.ttl),
                    "ip.proto": _hex(ip.proto),
                    "ip.checksum": _hex(ip.chksum),
                    "ip.src": bytes(map(int, str(ip.src).split("."))).hex(),
                    "ip.dst": bytes(map(int, str(ip.dst).split("."))).hex(),
                    "flow.bytes_l3": _hex(ip.len),
                }
            )
            ip_values = (int(ip.version), int(ip.proto), str(ip.src), str(ip.dst))

        direct_transport = packet[IP].payload if packet.haslayer(IP) else None
        if isinstance(direct_transport, TCP):
            tcp = direct_transport
            flags = int(tcp.flags)
            header_length = int(tcp.dataofs or 0) * 4
            l4_payload = bytes(tcp.payload)
            values.update(
                {
                    "tcp.srcport": _hex(tcp.sport),
                    "tcp.dstport": _hex(tcp.dport),
                    "tcp.seq_raw": _hex(tcp.seq),
                    "tcp.ack_raw": _hex(tcp.ack),
                    "tcp.hdr_len": _hex(header_length),
                    "tcp.len": _hex(len(l4_payload)),
                    "tcp.checksum": _hex(tcp.chksum),
                    "tcp.urgent_pointer": _hex(tcp.urgptr),
                    "tcp.window_size_value": _hex(tcp.window),
                    "tcp.flags": _hex(flags),
                    "tcp.flags.res": _hex(int(getattr(tcp, "reserved", 0))),
                    "tcp.flags.ae": "0",
                    "tcp.flags.cwr": _hex((flags >> 7) & 1),
                    "tcp.flags.ece": _hex((flags >> 6) & 1),
                    "tcp.flags.urg": _hex((flags >> 5) & 1),
                    "tcp.flags.ack": _hex((flags >> 4) & 1),
                    "tcp.flags.push": _hex((flags >> 3) & 1),
                    "tcp.flags.reset": _hex((flags >> 2) & 1),
                    "tcp.flags.syn": _hex((flags >> 1) & 1),
                    "tcp.flags.fin": _hex(flags & 1),
                    "flow.l4_payload_len": _hex(len(l4_payload)),
                }
            )
            raw_tcp = bytes(tcp)
            values.update(parse_tcp_options(raw_tcp[20:header_length]))
            if not flags & 0x02:
                values["tcp.window_size_scalefactor"] = "-1"
            values["tcp.seq"] = values["tcp.seq_raw"]
            values["tcp.ack"] = values["tcp.ack_raw"]
            values["tcp.window_size"] = values["tcp.window_size_value"]
            if ip_values is not None:
                ip_version, protocol, src_ip, dst_ip = ip_values
                flow_key = FlowKey.bidirectional(
                    ip_version=ip_version,
                    protocol=protocol,
                    src_address=src_ip,
                    dst_address=dst_ip,
                    src_port=int(tcp.sport),
                    dst_port=int(tcp.dport),
                )
                source = (src_ip, int(tcp.sport))
                left = (flow_key.left.address, flow_key.left.port)
                direction = "left_to_right" if source == left else "right_to_left"
                result = tracker.feed(
                    flow_key,
                    direction,
                    seq=int(tcp.seq) + (1 if int(tcp.flags) & 0x02 else 0),
                    payload=l4_payload,
                    timestamp=float(getattr(packet, "time", 0)),
                )
                values["tcp.stream"] = _hex(result.stream_id)
                parser_key = (flow_key.stable_string(), direction)
                parser = tls_parsers.get(parser_key)
                if parser is None and looks_like_tls_record(result.data):
                    parser = TLSStreamParser()
                    tls_parsers[parser_key] = parser
                if parser is not None:
                    records = parser.feed(result.data)
                    if records:
                        record = records[0]
                        values["tls.record.content_type"] = _hex(record.content_type)
                        values["tls.record.version"] = _hex(record.version)
                        values["tls.record.length"] = _hex(record.length)
                        if record.handshakes:
                            handshake = record.handshakes[0]
                            values["tls.handshake.type"] = _hex(handshake.handshake_type)
                            values["tls.handshake.length"] = _hex(handshake.length)
                            for name, raw_value in handshake.field_values().items():
                                if isinstance(raw_value, tuple):
                                    values[name] = "|".join(_hex(item) for item in raw_value)
                                elif isinstance(raw_value, int):
                                    values[name] = _hex(raw_value)
                                else:
                                    values[name] = str(raw_value)
        elif isinstance(direct_transport, UDP):
            udp = direct_transport
            l4_payload = bytes(udp.payload)
            values.update(
                {
                    "udp.srcport": _hex(udp.sport),
                    "udp.dstport": _hex(udp.dport),
                    "udp.length": _hex(udp.len),
                    "flow.l4_payload_len": _hex(len(l4_payload)),
                }
            )
            quic = parse_quic_long_header(l4_payload)
            if quic is not None:
                values["quic.is_long_header"] = "1"
                values["quic.version"] = _hex(quic.version)
                if quic.packet_type is not None:
                    values["quic.packet_type"] = _hex(quic.packet_type)

        for name, value in tuple(values.items()):
            if value not in (None, ""):
                try:
                    field = self.contract.field(name)
                except KeyError:
                    continue
                if validate_canonical_field_value(field, value):
                    statuses[name] = FieldStatus.PRESENT
                else:
                    values.pop(name, None)
                    statuses[name] = FieldStatus.MALFORMED
        return PacketRow(frame_number, values, statuses)

    def iter_rows(self, pcap_path: Path, label: str) -> Iterator[PacketRow]:
        inspection = self.inspect(pcap_path)
        if not inspection.supported:
            raise InputUnreadableError(str(pcap_path))
        tracker = BoundedFlowTracker()
        tls_parsers: dict[tuple[str, str], TLSStreamParser] = {}
        try:
            if inspection.capture_format in {"pcap", "pcap-ns"}:
                with RawPcapReader(str(pcap_path)) as reader:
                    frame_number = 0
                    for raw_packet, metadata in reader:
                        if len(raw_packet) < int(metadata.caplen):
                            break
                        frame_number += 1
                        try:
                            packet = Ether(raw_packet)
                        except Exception:
                            packet = Raw(raw_packet)
                        divisor = Decimal(1_000_000_000 if reader.nano else 1_000_000)
                        packet.time = Decimal(int(metadata.sec)) + Decimal(int(metadata.usec)) / divisor
                        packet.wirelen = int(metadata.wirelen)
                        yield self._row(packet, frame_number, label, tracker, tls_parsers)
                return
            with PcapReader(str(pcap_path)) as reader:
                for frame_number, packet in enumerate(reader, start=1):
                    yield self._row(packet, frame_number, label, tracker, tls_parsers)
        except UnsupportedCaptureError:
            raise
        except Exception as error:
            raise MalformedCaptureError(f"native capture read failed for {pcap_path}: {error}") from error
