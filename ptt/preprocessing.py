from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict

from utils.dataframe_tools import (
    consolidate_raw_csvs_memory_optimized,
    build_stream_id_from_five_tuple,
    global_stratified_split_memory_optimized,
)
from utils.pcap_fast_extract import convert_dataset_pcaps_to_label_csvs


USER_SETTINGS: Dict[str, Any] = {
    "raw_data_root": os.path.join("..", "TrafficData", "datasets_raw_add2"),
    "output_root": os.path.join("..", "TrafficData", "datasets_csv_v2"),
    "extract_config_path": os.path.join("Data", "field_extract_config_v2.yaml"),
    "dataset_name": "cstnet_tls_1.3",
    "force_overwrite": False,
    "run_step1_pcap_to_csv": True,
    "run_step2_consolidate": True,
    "run_step25_build_stream_id": True,
    "run_step3_split": True,
}


def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def run_preprocessing_v2(settings: Dict[str, Any]) -> Dict[str, Any]:
    dataset_name = str(settings["dataset_name"])
    raw_data_root = str(settings["raw_data_root"])
    output_root = str(settings["output_root"])
    extract_config_path = str(settings["extract_config_path"])
    force_overwrite = bool(settings.get("force_overwrite", False))

    pcap_dir = os.path.join(raw_data_root, dataset_name)
    raw_csv_dir = os.path.join(output_root, "datasets_csv", dataset_name)
    consolidated_csv = os.path.join(output_root, "datasets_consolidate", f"{dataset_name}.csv")
    split_dir = os.path.join(output_root, "datasets_split", dataset_name)
    report_path = os.path.join(output_root, "reports", f"{dataset_name}_preprocess_v2_report.json")

    report: Dict[str, Any] = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset_name": dataset_name,
        "paths": {
            "pcap_dir": pcap_dir,
            "raw_csv_dir": raw_csv_dir,
            "consolidated_csv": consolidated_csv,
            "split_dir": split_dir,
        },
        "steps": {},
    }

    if bool(settings.get("run_step1_pcap_to_csv", True)):
        if force_overwrite and os.path.isdir(raw_csv_dir):
            import shutil
            shutil.rmtree(raw_csv_dir)
        print("\n>>> [V2] Step 1/3: PCAP -> label CSVs (scapy fast extractor)")
        s1 = convert_dataset_pcaps_to_label_csvs(
            dataset_root=pcap_dir,
            output_dir=raw_csv_dir,
            config_path=extract_config_path,
        )
        report["steps"]["step1_pcap_to_csv"] = s1

    if bool(settings.get("run_step2_consolidate", True)):
        print("\n>>> [V2] Step 2/3: consolidate label CSVs")
        if force_overwrite and os.path.exists(consolidated_csv):
            os.remove(consolidated_csv)
        _ensure_parent(consolidated_csv)
        consolidate_raw_csvs_memory_optimized(raw_csv_dir, consolidated_csv)
        report["steps"]["step2_consolidate"] = {"ok": True, "path": consolidated_csv}

    if bool(settings.get("run_step25_build_stream_id", True)):
        print("\n>>> [V2] Step 2.5/3: build stream_id from five tuple")
        tmp_path = consolidated_csv + ".tmp_stream_id.csv"
        build_stream_id_from_five_tuple(
            input_csv_path=consolidated_csv,
            output_csv_path=tmp_path,
            chunksize=200000,
            drop_tcp_stream=True,
        )
        os.replace(tmp_path, consolidated_csv)
        report["steps"]["step25_stream_id"] = {"ok": True}

    if bool(settings.get("run_step3_split", True)):
        print("\n>>> [V2] Step 3/3: global split by flow")
        global_stratified_split_memory_optimized(
            consolidated_csv,
            split_dir,
            split_by_flow=True,
            flow_id_col="stream_id",
            stratify_by_flow_length=True,
            flow_length_bins=4,
        )
        report["steps"]["step3_split"] = {"ok": True, "path": split_dir}

    _ensure_parent(report_path)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[V2 Done] report: {report_path}")
    return report


def main() -> None:
    run_preprocessing_v2(USER_SETTINGS)


if __name__ == "__main__":
    main()
