from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from time import perf_counter
from typing import Any

from tqdm import tqdm

from utils.pcap_extract.native_engine import NativePacketExtractor
from utils.pcap_extract.router import ExtractorRouter
from utils.pcap_extract.schema import load_field_contract
from utils.pcap_extract.tshark_fields_engine import TsharkFieldsExtractor
from utils.pcap_extract.state import load_valid_completion, sha256_file, write_completion


CAPTURE_SUFFIXES = {".pcap", ".pcapng"}


def _label_fingerprint(
    pcaps: list[Path],
    *,
    contract_fingerprint: str,
    engine: str,
    engine_versions: dict[str, str],
    config_fingerprint: str | None,
    rows_per_flush: int,
) -> str:
    payload = {
        "contract_fingerprint": contract_fingerprint,
        "engine": engine,
        "engine_versions": engine_versions,
        "config_fingerprint": config_fingerprint,
        "rows_per_flush": rows_per_flush,
        "pcaps": [
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in pcaps
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def collect_pcaps_by_label(dataset_root: Path) -> dict[str, list[Path]]:
    root = dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    groups: dict[str, list[Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in CAPTURE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        label = relative.parts[0] if len(relative.parts) > 1 else path.stem.split("_")[0]
        groups.setdefault(label, []).append(path)
    return {label: sorted(paths) for label, paths in sorted(groups.items())}


def _append_contract_csv_binary(
    source: Path,
    destination,
    *,
    include_header: bool,
    expected_header: tuple[str, ...],
) -> None:
    """Append a writer-produced CSV shard without decoding and re-encoding rows."""
    with source.open("rb") as stream:
        header_bytes = stream.readline()
        try:
            parsed_header = tuple(next(csv.reader([header_bytes.decode("utf-8")])))
        except (UnicodeDecodeError, csv.Error, StopIteration) as error:
            raise RuntimeError(f"invalid CSV shard header: {source}") from error
        if parsed_header != expected_header:
            raise RuntimeError(
                f"CSV shard schema mismatch: {source}; "
                f"expected {len(expected_header)} columns, got {len(parsed_header)}"
            )
        if include_header:
            destination.write(header_bytes)
        shutil.copyfileobj(stream, destination, length=8 * 1024 * 1024)


def _compact_file_report(report: dict[str, Any]) -> dict[str, Any]:
    audit = report["audit"]
    return {
        "pcap": report["pcap"],
        "capture_id": report["capture_id"],
        "requested_mode": report["requested_mode"],
        "selected_engine": report["selected_engine"],
        "route_reason_codes": report["route_reason_codes"],
        "runtime_fallback_reason": report.get("runtime_fallback_reason"),
        "elapsed_seconds": report["elapsed_seconds"],
        "rows_written": audit["rows_written"],
        "warning_count": audit["warning_count"],
        "extra_field_counts": audit["extra_field_counts"],
    }


def _resolve_workers(workers: int | str | None) -> int:
    if workers in (None, "auto"):
        logical_cpus = os.cpu_count() or 1
        # Tshark is normally single-core per capture. Leave capacity for the
        # coordinator, filesystem, and desktop while still filling a 16-thread CPU.
        return max(1, min(8, round(logical_cpus * 0.375)))
    resolved = int(workers)
    if resolved < 1:
        raise ValueError("workers must be positive or 'auto'")
    return resolved


def convert_dataset_pcaps_to_label_csvs(
    dataset_root: str | Path,
    output_dir: str | Path,
    contract_path: str | Path,
    *,
    engine: str = "auto",
    force_overwrite: bool = False,
    rows_per_flush: int = 10_000,
    config_fingerprint: str | None = None,
    show_progress: bool = True,
    workers: int | str | None = 1,
    max_in_flight: int | None = None,
    report_detail: str = "full",
) -> dict[str, Any]:
    if report_detail not in {"summary", "jsonl", "full"}:
        raise ValueError("report_detail must be one of: summary, jsonl, full")
    resolved_workers = _resolve_workers(workers)
    resolved_max_in_flight = resolved_workers * 2 if max_in_flight is None else max_in_flight
    if resolved_max_in_flight < resolved_workers:
        raise ValueError("max_in_flight must be greater than or equal to workers")
    stage_started = perf_counter()
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    contract = load_field_contract(contract_path)
    router = ExtractorRouter(
        NativePacketExtractor(contract),
        TsharkFieldsExtractor(contract),
        mode=engine,
    )
    groups = collect_pcaps_by_label(dataset_root)
    engine_versions = {
        native.name: native.version
        for native in (router.native, router.tshark_fields)
    }
    fingerprint_engine_versions = (
        engine_versions if engine == "auto" else {engine: engine_versions[engine]}
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dir = output_dir / ".extract_state"
    summary: dict[str, Any] = {
        "engine": engine,
        "engine_versions": engine_versions,
        "config_fingerprint": config_fingerprint,
        "contract_fingerprint": contract.fingerprint,
        "labels": {},
        "total_packets": 0,
        "performance": {
            "workers": resolved_workers,
            "max_in_flight": resolved_max_in_flight,
            "report_detail": report_detail,
            "pcap_count": sum(len(pcaps) for pcaps in groups.values()),
            "input_bytes": sum(path.stat().st_size for pcaps in groups.values() for path in pcaps),
        },
    }
    with tempfile.TemporaryDirectory(prefix="pcap_extract_", dir=output_dir) as temporary_dir_name:
        temporary_dir = Path(temporary_dir_name)
        label_progress = tqdm(
            groups.items(),
            total=len(groups),
            desc="[1/3] PCAP types",
            unit="type",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for label, pcaps in label_progress:
            label_started = perf_counter()
            label_progress.set_postfix_str(f"type={label}")
            target = output_dir / f"{label}.csv"
            fingerprint = _label_fingerprint(
                pcaps,
                contract_fingerprint=contract.fingerprint,
                engine=engine,
                engine_versions=fingerprint_engine_versions,
                config_fingerprint=config_fingerprint,
                rows_per_flush=rows_per_flush,
            )
            completion_path = state_dir / f"{label}.json"
            if target.exists() and not force_overwrite:
                completion = load_valid_completion(completion_path, fingerprint)
                output_matches = (
                    completion is not None
                    and completion.get("csv_sha256") == sha256_file(target)
                )
                if output_matches:
                    packet_count = int(completion.get("packet_count", 0))
                    summary["total_packets"] += packet_count
                    summary["labels"][label] = {
                        "skipped": True,
                        "csv_path": str(target),
                        "fingerprint": fingerprint,
                        "packet_count": packet_count,
                        "completion_path": str(completion_path),
                    }
                    label_progress.set_postfix_str(f"type={label}, skipped")
                    continue
                raise RuntimeError(
                    f"existing CSV has no matching completion fingerprint or output hash: {target}. "
                    "Use force_overwrite=True after reviewing the input/config change."
                )
            combined = temporary_dir / f"{label}.combined.tmp"
            reports: list[dict[str, Any]] = []
            packet_count = 0
            details_path = state_dir / f"{label}.files.jsonl"
            details_temporary = details_path.with_suffix(details_path.suffix + ".tmp")
            details_stream = None
            if report_detail == "jsonl":
                state_dir.mkdir(parents=True, exist_ok=True)
                details_stream = details_temporary.open("w", encoding="utf-8", newline="\n")
            status_totals: Counter[str] = Counter()
            selected_engines: Counter[str] = Counter()
            fallback_reasons: Counter[str] = Counter()
            warning_count = 0
            elapsed_seconds = 0.0

            def task(index: int, pcap_path: Path) -> tuple[int, Path, dict[str, Any]]:
                part = temporary_dir / f"{label}.{index}.csv"
                relative_capture = pcap_path.resolve().relative_to(dataset_root.resolve()).as_posix()
                capture_id = hashlib.sha256(relative_capture.encode("utf-8")).hexdigest()
                report = router.extract_to_csv(
                    pcap_path,
                    label,
                    part,
                    contract,
                    rows_per_flush=rows_per_flush,
                    capture_id=capture_id,
                )
                return index, part, {"pcap": str(pcap_path), "capture_id": capture_id, **report}

            def consume(report: dict[str, Any]) -> None:
                nonlocal packet_count, warning_count, elapsed_seconds
                audit = report["audit"]
                packet_count += int(audit["rows_written"])
                selected_engines[str(report["selected_engine"])] += 1
                elapsed_seconds += float(report["elapsed_seconds"])
                reason = report.get("runtime_fallback_reason")
                if reason:
                    fallback_reasons[str(reason)] += 1
                warning_count += int(audit["warning_count"])
                for counts in audit["field_status_counts"].values():
                    for status, count in counts.items():
                        status_totals[status] += int(count)
                if report_detail == "full":
                    reports.append(report)
                elif details_stream is not None:
                    details_stream.write(json.dumps(_compact_file_report(report), ensure_ascii=False) + "\n")

            try:
                with combined.open("wb") as destination, ThreadPoolExecutor(
                    max_workers=resolved_workers,
                    thread_name_prefix="pcap-extract",
                ) as executor:
                    pending: dict[Future, int] = {}
                    completed: dict[int, tuple[Path, dict[str, Any]]] = {}
                    next_submit = 0
                    next_merge = 0

                    def submit_available() -> None:
                        nonlocal next_submit
                        while next_submit < len(pcaps) and len(pending) < resolved_max_in_flight:
                            future = executor.submit(task, next_submit, pcaps[next_submit])
                            pending[future] = next_submit
                            next_submit += 1

                    submit_available()
                    pcap_progress = tqdm(
                        total=len(pcaps),
                        desc=f"[1/3] {label}",
                        unit="pcap",
                        leave=False,
                        dynamic_ncols=True,
                        disable=not show_progress,
                    )
                    while pending:
                        done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                        for future in done:
                            pending.pop(future)
                            index, part, report = future.result()
                            completed[index] = (part, report)
                            pcap_progress.update(1)
                            pcap_progress.set_postfix_str(f"file={Path(report['pcap']).name}")
                        submit_available()
                        while next_merge in completed:
                            part, report = completed.pop(next_merge)
                            _append_contract_csv_binary(
                                part,
                                destination,
                                include_header=next_merge == 0,
                                expected_header=contract.columns,
                            )
                            consume(report)
                            part.unlink(missing_ok=True)
                            next_merge += 1
                    pcap_progress.close()
                    if completed or next_merge != len(pcaps):
                        raise RuntimeError(f"incomplete ordered merge for label {label}")
                if details_stream is not None:
                    details_stream.flush()
                    details_stream.close()
                    details_stream = None
                    os.replace(details_temporary, details_path)
            except BaseException:
                if details_stream is not None:
                    details_stream.close()
                details_temporary.unlink(missing_ok=True)
                raise
            os.replace(combined, target)
            aggregate_audit = {
                "selected_engine_files": dict(sorted(selected_engines.items())),
                "runtime_fallback_reasons": dict(sorted(fallback_reasons.items())),
                "field_status_totals": dict(sorted(status_totals.items())),
                "warning_count": warning_count,
                "elapsed_seconds": elapsed_seconds,
                "wall_seconds": perf_counter() - label_started,
            }
            completion = {
                "status": "COMPLETED",
                "fingerprint": fingerprint,
                "contract_fingerprint": contract.fingerprint,
                "engine": engine,
                "engine_versions": engine_versions,
                "config_fingerprint": config_fingerprint,
                "pcap_count": len(pcaps),
                "packet_count": packet_count,
                "csv_path": str(target),
                "csv_sha256": sha256_file(target),
                "audit": aggregate_audit,
            }
            write_completion(completion_path, completion)
            summary["total_packets"] += packet_count
            label_summary = {
                "pcap_count": len(pcaps),
                "packet_count": packet_count,
                "csv_path": str(target),
                "fingerprint": fingerprint,
                "completion_path": str(completion_path),
                "audit": aggregate_audit,
            }
            if report_detail == "full":
                label_summary["files"] = reports
            elif report_detail == "jsonl":
                label_summary["files_report_path"] = str(details_path)
            summary["labels"][label] = label_summary
            label_progress.set_postfix_str(f"type={label}, packets={packet_count}")
    wall_seconds = perf_counter() - stage_started
    summary["performance"].update(
        {
            "wall_seconds": wall_seconds,
            "pcaps_per_second": summary["performance"]["pcap_count"] / wall_seconds if wall_seconds else 0.0,
            "packets_per_second": summary["total_packets"] / wall_seconds if wall_seconds else 0.0,
            "input_mib_per_second": (
                summary["performance"]["input_bytes"] / (1024 * 1024) / wall_seconds
                if wall_seconds
                else 0.0
            ),
        }
    )
    return summary
