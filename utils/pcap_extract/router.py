from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterator

from utils.pcap_extract.base import (
    ExtractionError,
    FieldStatus,
    PacketExtractor,
    PacketRow,
    UnsupportedCaptureError,
)
from utils.pcap_extract.csv_writer import AtomicContractCsvWriter
from utils.pcap_extract.schema import FieldContract


@dataclass(frozen=True)
class ExtractionRoute:
    requested_mode: str
    selected_engine: str
    reason_codes: tuple[str, ...] = ()


class ExtractorRouter:
    MODES = {"auto", "native", "tshark_fields"}

    def __init__(
        self,
        native: PacketExtractor,
        tshark_fields: PacketExtractor,
        *,
        mode: str = "auto",
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown extraction mode: {mode}")
        self.native = native
        self.tshark_fields = tshark_fields
        self.mode = mode

    def route(self, pcap_path: Path) -> ExtractionRoute:
        if self.mode == "tshark_fields":
            return ExtractionRoute(self.mode, self.tshark_fields.name, ("explicit_tshark_fields",))
        inspection = self.native.inspect(pcap_path)
        if inspection.supported:
            return ExtractionRoute(self.mode, self.native.name, inspection.reason_codes)
        if self.mode == "native":
            raise UnsupportedCaptureError(
                f"native extractor cannot safely process {pcap_path}: {inspection.reason_codes}"
            )
        return ExtractionRoute(self.mode, self.tshark_fields.name, inspection.reason_codes)

    def _extractor(self, name: str) -> PacketExtractor:
        return self.native if name == self.native.name else self.tshark_fields

    def iter_rows(self, pcap_path: Path, label: str) -> Iterator[PacketRow]:
        route = self.route(pcap_path)
        yield from self._extractor(route.selected_engine).iter_rows(pcap_path, label)

    def extract_to_csv(
        self,
        pcap_path: Path,
        label: str,
        target_path: Path,
        contract: FieldContract,
        *,
        rows_per_flush: int = 10_000,
        capture_id: str | None = None,
    ) -> dict[str, object]:
        route = self.route(pcap_path)
        selected = self._extractor(route.selected_engine)
        fallback_reason: str | None = None
        started = perf_counter()
        try:
            with AtomicContractCsvWriter(target_path, contract, rows_per_flush=rows_per_flush) as writer:
                for row in selected.iter_rows(pcap_path, label):
                    writer.write(self._with_capture_id(row, capture_id))
                audit = writer.audit()
        except ExtractionError as error:
            if self.mode != "auto" or selected.name == self.tshark_fields.name or not error.recoverable:
                raise
            fallback_reason = error.reason_code
            selected = self.tshark_fields
            with AtomicContractCsvWriter(target_path, contract, rows_per_flush=rows_per_flush) as writer:
                for row in selected.iter_rows(pcap_path, label):
                    writer.write(self._with_capture_id(row, capture_id))
                audit = writer.audit()
        return {
            "requested_mode": self.mode,
            "selected_engine": selected.name,
            "route_reason_codes": list(route.reason_codes),
            "runtime_fallback_reason": fallback_reason,
            "elapsed_seconds": perf_counter() - started,
            "audit": audit,
        }

    @staticmethod
    def _with_capture_id(row: PacketRow, capture_id: str | None) -> PacketRow:
        if capture_id is None:
            return row
        values = dict(row.values)
        statuses = dict(row.field_status)
        values["capture.id"] = capture_id
        statuses["capture.id"] = FieldStatus.PRESENT
        return PacketRow(row.frame_number, values, statuses, row.warnings)
