from __future__ import annotations

import csv
import ipaddress
import queue
import subprocess
import threading
from pathlib import Path
from typing import Iterator

from utils.field_value_codec import canonicalize_source_value
from utils.pcap_extract.base import (
    ExtractorProcessError,
    FieldStatus,
    InputUnreadableError,
    InspectionResult,
    PacketRow,
)
from utils.pcap_extract.schema import (
    FieldContract,
    FieldSpec,
    validate_canonical_field_value,
)


def normalize_tshark_value(value: str, field: FieldSpec, *, aggregator: str = "|") -> str:
    value = value.strip()
    if not value:
        return ""
    field_type = field.field_type
    if field_type != "multi_hex_integer" and aggregator in value:
        value = value.split(aggregator, 1)[0]
    if value.casefold() in {"true", "set", "yes"}:
        value = "1"
    elif value.casefold() in {"false", "not set", "no"}:
        value = "0"
    if field_type in {"hex_integer", "decimal_integer", "multi_hex_integer"}:
        normalized = canonicalize_source_value(
            value,
            field_type=field_type,
            source_format=field.engine_source_formats.get("tshark_fields", "auto"),
            separator=aggregator,
        )
        return normalized or ""
    if field_type == "mac_address":
        return value.lower().replace(":", "").replace("-", "")
    if field_type in {"ipv4_address", "ipv6_address"}:
        return ipaddress.ip_address(value).packed.hex()
    if field_type == "hex_bytes":
        return value.lower().replace("0x", "").replace(":", "").replace(" ", "")
    if field_type in {"epoch_decimal", "string"}:
        return value
    raise ValueError(f"unsupported normalization type for {field.name}: {field_type}")


def is_tolerable_truncated_tail(returncode: int, stderr: str) -> bool:
    message = stderr.casefold()
    return returncode == 2 and "cut short in the middle of a packet" in message


class TsharkFieldsExtractor:
    name = "tshark_fields"
    version = "tshark-fields-v2"

    def __init__(
        self,
        contract: FieldContract,
        *,
        executable: str = "tshark",
        aggregator: str = "|",
    ) -> None:
        if self.name not in contract.engines:
            raise ValueError(f"contract does not define {self.name} capabilities")
        self.contract = contract
        self.executable = executable
        self.aggregator = aggregator
        self._source_fields = self._build_source_fields()

    def _build_source_fields(self) -> tuple[str, ...]:
        sources: list[str] = []
        for field in self.contract.fields:
            support = field.engine_support[self.name]
            if support == "unsupported" or field.name in {"label", "capture.id"}:
                continue
            source = field.engine_sources.get(self.name, field.name)
            if source not in sources:
                sources.append(source)
        return tuple(sources)

    def command(self, pcap_path: Path) -> list[str]:
        command = [
            self.executable,
            "-n",
            "-r",
            str(pcap_path),
            "-T",
            "fields",
            "-E",
            "separator=/t",
            "-E",
            "quote=d",
            "-E",
            "header=n",
            "-E",
            "occurrence=a",
            "-E",
            f"aggregator={self.aggregator}",
        ]
        for source in self._source_fields:
            command.extend(["-e", source])
        return command

    def inspect(self, pcap_path: Path) -> InspectionResult:
        path = Path(pcap_path)
        if not path.is_file():
            return InspectionResult(
                pcap_path=path,
                supported=False,
                reason_codes=(InputUnreadableError.reason_code,),
            )
        capture_format = "pcapng" if path.suffix.lower() == ".pcapng" else "pcap"
        return InspectionResult(pcap_path=path, supported=True, capture_format=capture_format)

    def _derived_value(self, field: FieldSpec, raw: dict[str, str]) -> str:
        if field.name == "flow.bytes_l3":
            return raw.get("ip.len", "")
        if field.name == "flow.l4_payload_len":
            if raw.get("tcp.len"):
                return raw["tcp.len"]
            if raw.get("udp.length"):
                udp_length = int(raw["udp.length"], 10)
                return str(max(0, udp_length - 8))
            return ""
        if field.name == "quic.is_long_header":
            header_form = raw.get("quic.header_form", "")
            if not header_form:
                return ""
            return "1" if int(header_form, 0) else "0"
        source = field.engine_sources.get(self.name, field.name)
        return raw.get(source, "")

    def _packet_row(self, values: list[str], label: str, fallback_number: int) -> PacketRow:
        raw = dict(zip(self._source_fields, values))
        output: dict[str, str | None] = {}
        statuses: dict[str, FieldStatus] = {}
        for field in self.contract.fields:
            support = field.engine_support[self.name]
            if field.name == "label":
                value = label
            elif support == "unsupported":
                statuses[field.name] = FieldStatus.UNSUPPORTED
                continue
            elif support == "derived":
                value = self._derived_value(field, raw)
            else:
                source = field.engine_sources.get(self.name, field.name)
                value = raw.get(source, "")
            if value == "":
                statuses[field.name] = FieldStatus.ABSENT
                continue
            try:
                output[field.name] = normalize_tshark_value(value, field, aggregator=self.aggregator)
                if validate_canonical_field_value(field, output[field.name]):
                    statuses[field.name] = FieldStatus.PRESENT
                else:
                    output.pop(field.name, None)
                    statuses[field.name] = FieldStatus.MALFORMED
            except (ValueError, ipaddress.AddressValueError):
                statuses[field.name] = FieldStatus.MALFORMED

        frame_value = output.get("frame.number")
        ip_protocol = output.get("ip.proto")
        if ip_protocol:
            protocol = int(str(ip_protocol), 16)
            suppressed_prefixes: tuple[str, ...]
            if protocol == 6:
                suppressed_prefixes = ("udp.", "quic.")
            elif protocol == 17:
                suppressed_prefixes = ("tcp.", "tls.")
            else:
                suppressed_prefixes = ("tcp.", "udp.", "tls.", "quic.")
            for name in tuple(output):
                if name.startswith(suppressed_prefixes) or (
                    name == "flow.l4_payload_len" and protocol not in {6, 17}
                ):
                    output.pop(name, None)
                    statuses[name] = FieldStatus.NOT_APPLICABLE
        frame_number = int(str(frame_value), 16) if frame_value else fallback_number
        return PacketRow(
            frame_number=frame_number,
            values=output,
            field_status=statuses,
        )

    def iter_rows(self, pcap_path: Path, label: str) -> Iterator[PacketRow]:
        inspection = self.inspect(pcap_path)
        if not inspection.supported:
            raise InputUnreadableError(str(pcap_path))
        try:
            process = subprocess.Popen(
                self.command(Path(pcap_path)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError as error:
            raise ExtractorProcessError(f"tshark executable not found: {self.executable}") from error
        assert process.stdout is not None
        assert process.stderr is not None
        stderr_lines: queue.Queue[str] = queue.Queue()

        def drain_stderr() -> None:
            for line in process.stderr:
                stderr_lines.put(line)

        stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        stderr_thread.start()
        reader = csv.reader(process.stdout, delimiter="\t", quotechar='"')
        try:
            for frame_index, values in enumerate(reader, start=1):
                if len(values) < len(self._source_fields):
                    values.extend([""] * (len(self._source_fields) - len(values)))
                yield self._packet_row(values[: len(self._source_fields)], label, frame_index)
        finally:
            process.stdout.close()
            returncode = process.wait()
            stderr_thread.join(timeout=5)
            stderr = "".join(list(stderr_lines.queue)).strip()
            if returncode != 0 and not is_tolerable_truncated_tail(returncode, stderr):
                raise ExtractorProcessError(
                    f"tshark fields failed for {pcap_path} with exit {returncode}: {stderr}"
                )
