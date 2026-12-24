from __future__ import annotations

import csv
import os
import uuid
from collections import Counter
from pathlib import Path
from types import TracebackType
from typing import TextIO

from utils.pcap_extract.base import FieldStatus, PacketRow
from utils.pcap_extract.schema import FieldContract


class AtomicContractCsvWriter:
    def __init__(
        self,
        target_path: Path | str,
        contract: FieldContract,
        *,
        rows_per_flush: int = 10_000,
    ) -> None:
        if rows_per_flush < 1:
            raise ValueError("rows_per_flush must be positive")
        self.target_path = Path(target_path)
        self.contract = contract
        self.rows_per_flush = rows_per_flush
        self.temporary_path = self.target_path.with_name(
            f".{self.target_path.name}.{uuid.uuid4().hex}.tmp"
        )
        self._stream: TextIO | None = None
        self._writer: csv.DictWriter | None = None
        self.rows_written = 0
        self.warning_count = 0
        self.extra_field_counts: Counter[str] = Counter()
        self.status_counts: dict[str, Counter[FieldStatus]] = {
            name: Counter() for name in contract.columns
        }

    def __enter__(self) -> "AtomicContractCsvWriter":
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.temporary_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._stream,
            fieldnames=list(self.contract.columns),
            extrasaction="ignore",
            lineterminator="\n",
        )
        self._writer.writeheader()
        return self

    def _cell(self, row: PacketRow, name: str) -> str | None:
        explicit_status = row.field_status.get(name)
        value = row.values.get(name)
        status = explicit_status or (
            FieldStatus.PRESENT if value not in (None, "") else FieldStatus.ABSENT
        )
        if status is FieldStatus.PRESENT:
            if value is None:
                raise ValueError(f"field marked present without a value: {name}")
            cell = str(value)
        else:
            cell = self.contract.field(name).status_values[status.value]
        self.status_counts[name][status] += 1
        return cell

    def write(self, row: PacketRow) -> None:
        if self._writer is None or self._stream is None:
            raise RuntimeError("writer must be used as a context manager")
        unexpected = set(row.values) - set(self.contract.columns)
        unexpected.update(set(row.field_status) - set(self.contract.columns))
        self.extra_field_counts.update(unexpected)
        output = {name: self._cell(row, name) for name in self.contract.columns}
        self._writer.writerow(output)
        self.rows_written += 1
        self.warning_count += len(row.warnings)
        if self.rows_written % self.rows_per_flush == 0:
            self._stream.flush()

    def audit(self) -> dict[str, object]:
        return {
            "schema_fingerprint": self.contract.fingerprint,
            "rows_written": self.rows_written,
            "warning_count": self.warning_count,
            "extra_field_counts": dict(sorted(self.extra_field_counts.items())),
            "field_status_counts": {
                name: {status.value: count for status, count in sorted(counts.items(), key=lambda x: x[0].value)}
                for name, counts in self.status_counts.items()
                if counts
            },
        }

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if self._stream is not None:
            self._stream.flush()
            self._stream.close()
        if exc_type is None:
            os.replace(self.temporary_path, self.target_path)
        else:
            self.temporary_path.unlink(missing_ok=True)
        self._stream = None
        self._writer = None
        return False
