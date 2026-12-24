from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Dict

import yaml

from utils.dataframe_tools import (
    consolidate_raw_csvs_memory_optimized,
    build_stream_id_from_five_tuple,
    global_stratified_split_memory_optimized,
)
from utils.pcap_extract.dataset import convert_dataset_pcaps_to_label_csvs
from utils.pcap_extract.state import sha256_file


USER_SETTINGS: Dict[str, Any] = {
    "raw_data_root": os.path.join("..", "TrafficData", "datasets_raw_add2"),
    "output_root": os.path.join("..", "TrafficData", "datasets_csv_v2"),
    "extract_config_path": os.path.join("Data", "field_extract_config_v2.yaml"),
    "field_contract_path": os.path.join("Data", "pcap_field_contract_v1.yaml"),
    "extract_engine": "tshark_fields",
    "dataset_name": "cstnet_tls_1.3",
    "force_overwrite": False,
    "run_step1_pcap_to_csv": True,
    "run_step2_consolidate": True,
    "run_step25_build_stream_id": True,
    "run_step3_split": True,
    "flow_balance_mode": "count",
    "split_random_state": 42,
    "show_progress": True,
    "extract_workers": "auto",
    "extract_max_in_flight": None,
    "extract_report_detail": "jsonl",
}


def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def run_preprocessing_v2(settings: Dict[str, Any]) -> Dict[str, Any]:
    dataset_name = str(settings["dataset_name"])
    source_dataset_name = str(settings.get("source_dataset_name") or dataset_name)
    raw_data_root = str(settings["raw_data_root"])
    output_root = str(settings["output_root"])
    extract_config_path = str(settings.get("extract_config_path", "Data/field_extract_config_v2.yaml"))
    with open(extract_config_path, "r", encoding="utf-8") as stream:
        extractor_config = yaml.safe_load(stream).get("extractor", {})
    field_contract_path = str(
        settings.get(
            "field_contract_path",
            extractor_config.get("field_contract", "Data/pcap_field_contract_v1.yaml"),
        )
    )
    extract_engine = str(settings.get("extract_engine", extractor_config.get("engine", "auto")))
    extract_config_fingerprint = sha256_file(Path(extract_config_path))
    force_overwrite = bool(settings.get("force_overwrite", False))
    show_progress = bool(settings.get("show_progress", True))
    extract_workers = settings.get("extract_workers", "auto")
    extract_max_in_flight = settings.get("extract_max_in_flight")
    extract_report_detail = str(settings.get("extract_report_detail", "jsonl"))
    flow_balance_mode = str(settings.get("flow_balance_mode", "count"))
    split_random_state = int(settings.get("split_random_state", 42))

    pcap_dir = os.path.join(raw_data_root, source_dataset_name)
    raw_csv_dir = os.path.join(output_root, "datasets_csv", dataset_name)
    consolidated_csv = os.path.join(output_root, "datasets_consolidate", f"{dataset_name}.csv")
    split_dir = os.path.join(output_root, "datasets_split", dataset_name)
    report_path = os.path.join(output_root, "reports", f"{dataset_name}_preprocess_v2_report.json")

    report: Dict[str, Any] = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset_name": dataset_name,
        "source_dataset_name": source_dataset_name,
        "paths": {
            "pcap_dir": pcap_dir,
            "raw_csv_dir": raw_csv_dir,
            "consolidated_csv": consolidated_csv,
            "split_dir": split_dir,
            "extract_config": extract_config_path,
            "flow_balance_mode": flow_balance_mode,
        },
        "steps": {},
        "performance": {},
    }

    def finish_timing(name: str, wall_started: float, cpu_started: float) -> None:
        report["performance"][name] = {
            "wall_seconds": perf_counter() - wall_started,
            "parent_cpu_seconds": process_time() - cpu_started,
        }

    if bool(settings.get("run_step1_pcap_to_csv", True)):
        wall_started, cpu_started = perf_counter(), process_time()
        if force_overwrite and os.path.isdir(raw_csv_dir):
            import shutil
            shutil.rmtree(raw_csv_dir)
        print(f"\n>>> [V2] Step 1/3: PCAP -> label CSVs (engine={extract_engine})")
        s1 = convert_dataset_pcaps_to_label_csvs(
            dataset_root=pcap_dir,
            output_dir=raw_csv_dir,
            contract_path=field_contract_path,
            engine=extract_engine,
            force_overwrite=force_overwrite,
            config_fingerprint=extract_config_fingerprint,
            show_progress=show_progress,
            workers=extract_workers,
            max_in_flight=extract_max_in_flight,
            report_detail=extract_report_detail,
        )
        report["steps"]["step1_pcap_to_csv"] = s1
        finish_timing("step1_pcap_to_csv", wall_started, cpu_started)

    if bool(settings.get("run_step2_consolidate", True)):
        wall_started, cpu_started = perf_counter(), process_time()
        print("\n>>> [V2] Step 2/3: consolidate label CSVs")
        if force_overwrite and os.path.exists(consolidated_csv):
            os.remove(consolidated_csv)
        _ensure_parent(consolidated_csv)
        s2 = consolidate_raw_csvs_memory_optimized(
            raw_csv_dir,
            consolidated_csv,
            show_progress=show_progress,
        )
        report["steps"]["step2_consolidate"] = {
            "ok": True,
            "path": consolidated_csv,
            **(s2 or {}),
        }
        finish_timing("step2_consolidate", wall_started, cpu_started)

    if bool(settings.get("run_step25_build_stream_id", True)):
        wall_started, cpu_started = perf_counter(), process_time()
        print("\n>>> [V2] Step 2.5/3: build stream_id from five tuple")
        tmp_path = consolidated_csv + ".tmp_stream_id.csv"
        expected_rows = report["steps"].get("step2_consolidate", {}).get("row_count")
        stream_summary = build_stream_id_from_five_tuple(
            input_csv_path=consolidated_csv,
            output_csv_path=tmp_path,
            chunksize=200000,
            drop_tcp_stream=True,
            expected_total_rows=expected_rows,
            show_progress=show_progress,
        )
        os.replace(tmp_path, consolidated_csv)
        report["steps"]["step25_stream_id"] = {"ok": True, **stream_summary}
        finish_timing("step25_stream_id", wall_started, cpu_started)

    if bool(settings.get("run_step3_split", True)):
        wall_started, cpu_started = perf_counter(), process_time()
        print("\n>>> [V2] Step 3/3: global split by flow")
        expected_rows = report["steps"].get("step25_stream_id", {}).get("row_count")
        if expected_rows is None:
            expected_rows = report["steps"].get("step2_consolidate", {}).get("row_count")
        global_stratified_split_memory_optimized(
            consolidated_csv,
            split_dir,
            split_by_flow=True,
            flow_id_col="stream_id",
            stratify_by_flow_length=True,
            flow_length_bins=4,
            flow_balance_mode=flow_balance_mode,
            random_state=split_random_state,
            expected_total_rows=expected_rows,
            show_progress=show_progress,
        )
        report["steps"]["step3_split"] = {
            "ok": True,
            "path": split_dir,
            "flow_balance_mode": flow_balance_mode,
            "random_state": split_random_state,
        }
        finish_timing("step3_split", wall_started, cpu_started)

    report["performance"]["total"] = {
        "wall_seconds": sum(
            values["wall_seconds"]
            for name, values in report["performance"].items()
            if name != "total"
        ),
        "parent_cpu_seconds": sum(
            values["parent_cpu_seconds"]
            for name, values in report["performance"].items()
            if name != "total"
        ),
    }

    _ensure_parent(report_path)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[V2 Done] report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the contract-driven PCAP preprocessing pipeline.")
    parser.add_argument("--dataset-name", default=USER_SETTINGS["dataset_name"])
    parser.add_argument(
        "--source-dataset-name",
        help="Raw-PCAP directory name when it differs from the output dataset name.",
    )
    parser.add_argument("--raw-data-root", default=USER_SETTINGS["raw_data_root"])
    parser.add_argument("--output-root", default=USER_SETTINGS["output_root"])
    parser.add_argument("--extract-config", default=USER_SETTINGS["extract_config_path"])
    parser.add_argument("--field-contract", default=USER_SETTINGS["field_contract_path"])
    parser.add_argument(
        "--engine",
        choices=("auto", "native", "tshark_fields"),
        default=USER_SETTINGS["extract_engine"],
    )
    parser.add_argument("--force-overwrite", action="store_true")
    parser.add_argument(
        "--flow-balance-mode",
        choices=("count", "packet"),
        default=USER_SETTINGS["flow_balance_mode"],
    )
    parser.add_argument("--split-seed", type=int, default=USER_SETTINGS["split_random_state"])
    parser.add_argument("--no-progress", action="store_true", help="Disable preprocessing progress bars.")
    parser.add_argument(
        "--workers",
        default=USER_SETTINGS["extract_workers"],
        help="Concurrent PCAP extractors: a positive integer or 'auto'.",
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=USER_SETTINGS["extract_max_in_flight"],
        help="Maximum submitted or completed PCAP shards awaiting ordered merge.",
    )
    parser.add_argument(
        "--report-detail",
        choices=("summary", "jsonl", "full"),
        default=USER_SETTINGS["extract_report_detail"],
        help="Per-PCAP audit detail storage; jsonl keeps the main report compact.",
    )
    args = parser.parse_args()
    settings = {
        **USER_SETTINGS,
        "dataset_name": args.dataset_name,
        "source_dataset_name": args.source_dataset_name,
        "raw_data_root": args.raw_data_root,
        "output_root": args.output_root,
        "extract_config_path": args.extract_config,
        "field_contract_path": args.field_contract,
        "extract_engine": args.engine,
        "force_overwrite": args.force_overwrite,
        "flow_balance_mode": args.flow_balance_mode,
        "split_random_state": args.split_seed,
        "show_progress": not args.no_progress,
        "extract_workers": args.workers,
        "extract_max_in_flight": args.max_in_flight,
        "extract_report_detail": args.report_detail,
    }
    run_preprocessing_v2(settings)


if __name__ == "__main__":
    main()
