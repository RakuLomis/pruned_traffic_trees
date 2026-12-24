from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator, Mapping, Protocol, runtime_checkable


class FieldStatus(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    NOT_APPLICABLE = "not_applicable"
    MALFORMED = "malformed"
    UNSUPPORTED = "unsupported"


class ExtractionError(RuntimeError):
    """Base class for classified extraction failures."""

    reason_code = "extraction_error"
    recoverable = False


class InputUnreadableError(ExtractionError):
    reason_code = "input_unreadable"


class UnsupportedCaptureError(ExtractionError):
    reason_code = "unsupported_capture"
    recoverable = True


class UnsupportedRequiredFieldError(ExtractionError):
    reason_code = "unsupported_required_field"
    recoverable = True


class MalformedCaptureError(ExtractionError):
    reason_code = "malformed_capture"
    recoverable = True


class ExtractorProcessError(ExtractionError):
    reason_code = "extractor_process_failed"
    recoverable = True


@dataclass(frozen=True)
class PacketRow:
    frame_number: int
    values: Mapping[str, str | None]
    field_status: Mapping[str, FieldStatus] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.frame_number < 1:
            raise ValueError("frame_number must be positive")
        unknown_statuses = {
            name: value
            for name, value in self.field_status.items()
            if not isinstance(value, FieldStatus)
        }
        if unknown_statuses:
            raise TypeError(f"field_status values must be FieldStatus: {unknown_statuses}")


@dataclass(frozen=True)
class InspectionResult:
    pcap_path: Path
    supported: bool
    capture_format: str | None = None
    link_type: int | None = None
    packet_count_hint: int | None = None
    reason_codes: tuple[str, ...] = ()
    unsupported_required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractionSummary:
    engine: str
    pcap_path: Path
    packet_count: int
    warning_count: int
    field_status_counts: Mapping[str, Mapping[FieldStatus, int]]
    reason_codes: tuple[str, ...] = ()


@runtime_checkable
class PacketExtractor(Protocol):
    name: str

    def inspect(self, pcap_path: Path) -> InspectionResult:
        ...

    def iter_rows(self, pcap_path: Path, label: str) -> Iterator[PacketRow]:
        ...
