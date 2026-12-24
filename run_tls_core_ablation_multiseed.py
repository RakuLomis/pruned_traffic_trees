from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch

import ngi_e2e_full_pipeline as e2e
import sparse_e2e_full_pipeline as sparse
import ssl_distill_comparison as ssl
from ssl_distill_comparison import set_seed, to_jsonable
from utils.stage_a_watchdog import supervise_command


PROMOTION_DEFAULTS = {
    "minimum_mean_macro_f1_delta": 0.005,
    "maximum_single_seed_regression": 0.01,
    "maximum_validation_test_gap_increase": 0.01,
}

SIMPLIFICATION_DEFAULTS = {
    "minimum_paired_results": 3,
    "minimum_mean_macro_f1_delta": -0.003,
    "maximum_single_seed_regression": 0.01,
    "maximum_validation_test_gap_increase": 0.01,
    "maximum_macro_f1_std_increase": 0.005,
    "minimum_mean_stage_a_speedup": 0.03,
}


def _merge_drop_field_names(
    default_names: list[str] | tuple[str, ...],
    additional_names: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Return a stable, de-duplicated default-plus-experiment drop list."""

    merged: list[str] = []
    seen: set[str] = set()
    for raw_name in [*default_names, *(additional_names or [])]:
        name = str(raw_name).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        merged.append(name)
    return merged


def _alignment_contract_sha256(result: dict[str, Any]) -> str:
    """Fingerprint every locked input while excluding the tested Stage-A factor."""

    cfg = result.get("config", {})
    contract = {
        "git_commit": result.get("code_fingerprint", {}).get("git_commit"),
        "git_dirty": result.get("code_fingerprint", {}).get("git_dirty"),
        "tracked_diff_sha256": result.get("code_fingerprint", {}).get(
            "tracked_diff_sha256"
        ),
        "dataset_ready_fingerprint": result.get("dataset_fingerprint", {}).get(
            "ready_fingerprint"
        ),
        "split_sha256": result.get("split_manifest_fingerprint", {}).get("sha256"),
        "field_config_sha256": result.get("field_config_fingerprint", {}).get("sha256"),
        "vocabulary_sha256": result.get("vocabulary_fingerprint", {}).get("sha256"),
        "view_id": result.get("view_id"),
        "include_field_names": cfg.get("include_field_names"),
        "include_label_names": cfg.get("include_label_names"),
        "dataset_backend": cfg.get("dataset_backend"),
        "packet_selection_policy": cfg.get("packet_selection_policy"),
        "stage_a_epochs": cfg.get("stage_a_epochs"),
        "stage_b_epochs": cfg.get("stage_b_epochs"),
        "stage_a_selection_policy": cfg.get("stage_a_selection_policy"),
        "ssl_mask_semantics": cfg.get("ssl_mask_semantics"),
        "mask_ratio": cfg.get("mask_ratio"),
        "flow_pool_mode": cfg.get("flow_pool_mode"),
        "packets_per_flow": cfg.get("flow_micro_packets_per_flow"),
        "flows_per_batch": cfg.get("flow_macro_flows_per_batch"),
        "enabled_layers": cfg.get("enabled_layers"),
        "use_ip_address": cfg.get("use_ip_address"),
        "use_mac_address": cfg.get("use_mac_address"),
        "use_port": cfg.get("use_port"),
        "virtual_sink": cfg.get("enable_virtual_sink"),
        "drop_field_names": cfg.get("drop_field_names"),
        "teacher_hidden_dim": cfg.get("teacher_hidden_dim"),
        "student_hidden_dim": cfg.get("student_hidden_dim"),
        "num_heads": cfg.get("num_heads"),
        "dropout_rate": cfg.get("dropout_rate"),
        "stage_a_lr": cfg.get("stage_a_lr"),
        "stage_b_lr": cfg.get("stage_b_lr"),
        "temperature": cfg.get("temperature"),
        "lambda_inst": cfg.get("lambda_inst"),
    }
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stage_a_layer_pairs_sha256(result: dict[str, Any]) -> str:
    """Fingerprint the tested pair topology separately from the locked contract."""

    stage_a = result.get("stage_a_info", {})
    pairs = stage_a.get("stage_a_layer_pairs")
    if pairs is None and stage_a.get("mode") == "three_phase":
        pairs = stage_a.get("phase_a3_joint", {}).get("stage_a_layer_pairs")
    encoded = json.dumps(pairs or [], sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _stage_b_finetune_policy_sha256(result: dict[str, Any]) -> str:
    cfg = result.get("config", {})
    policy = {
        "head_gate_warmup_epochs": cfg.get("stage_b_head_gate_warmup_epochs", 0),
        "gate_lr_multiplier": cfg.get("stage_b_gate_lr_multiplier", 1.0),
        "expert_lr_multiplier": cfg.get("stage_b_expert_lr_multiplier", 1.0),
        "shared_embedding_lr_multiplier": cfg.get(
            "stage_b_shared_embedding_lr_multiplier", 1.0
        ),
        "l2_sp_weight": cfg.get("stage_b_l2_sp_weight", 0.0),
        "shared_l2_sp_weight": cfg.get("stage_b_shared_l2_sp_weight", 0.0),
        "l2_sp_groups": cfg.get("stage_b_l2_sp_groups"),
        "route_anchor_weight": cfg.get("stage_b_route_anchor_weight", 0.0),
        "route_anchor_tolerance": cfg.get(
            "stage_b_route_anchor_tolerance", 0.05
        ),
    }
    encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_layer_pair(value: str) -> dict[str, Any]:
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) not in {3, 4, 5, 6, 7, 8} or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(
            "layer pair must be EXPERT_A,EXPERT_B,WEIGHT"
            "[,MIN_VALID_FLOWS[,PRESENCE_SCOPE[,LOSS_MODE"
            "[,WEIGHT_SCHEDULE[,WARMUP_EPOCHS]]]]]"
        )
    try:
        weight = float(parts[2])
        min_valid = int(parts[3]) if len(parts) >= 4 else 2
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid layer pair numeric value: {value!r}") from exc
    if weight < 0.0 or min_valid < 2:
        raise argparse.ArgumentTypeError(
            "layer pair weight must be non-negative and MIN_VALID_FLOWS at least 2"
        )
    presence_scope = parts[4].lower() if len(parts) >= 5 else "independent_flow"
    if presence_scope not in {"independent_flow", "shared_packet"}:
        raise argparse.ArgumentTypeError(
            "PRESENCE_SCOPE must be independent_flow or shared_packet"
        )
    loss_mode = parts[5].lower() if len(parts) >= 6 else "flow_nt_xent"
    if loss_mode not in {"flow_nt_xent", "positive_cosine"}:
        raise argparse.ArgumentTypeError(
            "LOSS_MODE must be flow_nt_xent or positive_cosine"
        )
    weight_schedule = parts[6].lower() if len(parts) >= 7 else "constant"
    if weight_schedule not in {"constant", "linear_warmup"}:
        raise argparse.ArgumentTypeError(
            "WEIGHT_SCHEDULE must be constant or linear_warmup"
        )
    try:
        warmup_epochs = int(parts[7]) if len(parts) >= 8 else 1
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid WARMUP_EPOCHS: {value!r}") from exc
    if warmup_epochs < 1:
        raise argparse.ArgumentTypeError("WARMUP_EPOCHS must be at least 1")
    return {
        "experts": [parts[0], parts[1]],
        "weight": weight,
        "min_valid_flows": min_valid,
        "presence_scope": presence_scope,
        "loss_mode": loss_mode,
        "weight_schedule": weight_schedule,
        "warmup_epochs": warmup_epochs,
    }


def _resolve_layer_consistency_settings(
    mode: str,
    layer_pairs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode == "off":
        if layer_pairs:
            raise ValueError(
                "--layer-consistency-mode off cannot be combined with "
                "--stage-a-layer-pair"
            )
        return {
            "layer_consistency_mode": "off",
            "enable_layer_consistency": False,
            "lambda_layer": 0.0,
            "stage_a_layer_pairs": [],
        }
    return {
        "layer_consistency_mode": normalized_mode,
        "enable_layer_consistency": True,
        "lambda_layer": float(sparse.USER_SETTINGS.get("lambda_layer", 0.2)),
        "stage_a_layer_pairs": layer_pairs,
    }


def _result_row(view_id: str, seed: int, result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["test_metrics"]
    stage_a = result.get("stage_a_info", {})
    stage_b = result.get("stage_b_info", {})
    layer_pairs = stage_a.get("stage_a_layer_pairs")
    if layer_pairs is None and stage_a.get("mode") == "three_phase":
        layer_pairs = stage_a.get("phase_a3_joint", {}).get("stage_a_layer_pairs")
    best_val = stage_b.get("best_val_f1_macro")
    return {
        "view": view_id,
        "seed": seed,
        "accuracy": float(metrics["accuracy"]),
        "f1_macro": float(metrics["f1_macro"]),
        "precision_macro": float(metrics["precision_macro"]),
        "recall_macro": float(metrics["recall_macro"]),
        "f1_weighted": float(metrics["f1_weighted"]),
        "loss": float(metrics["loss"]),
        "params_total": int(result["params"]["total"]),
        "forward_flops_per_batch": int(result["flops_current"]["forward_flops_per_batch"]),
        "active_experts": result.get("model_scope", {}).get("active_experts"),
        "stage_a_selected_epoch": stage_a.get("selected_epoch"),
        "stage_a_layer_pairs": json.dumps(layer_pairs, ensure_ascii=False, sort_keys=True),
        "stage_b_best_epoch": stage_b.get("best_epoch"),
        "stage_b_best_val_f1_macro": best_val,
        "validation_test_f1_gap": (
            float(best_val) - float(metrics["f1_macro"])
            if best_val is not None
            else None
        ),
        "stage_a_elapsed_seconds": stage_a.get("elapsed_seconds"),
        "stage_a_steps_per_second": stage_a.get("steps_per_second"),
        "stage_a_cuda_peak_allocated_bytes": stage_a.get("cuda_peak_allocated_bytes"),
        "stage_a_cuda_peak_reserved_bytes": stage_a.get("cuda_peak_reserved_bytes"),
        "stage_b_elapsed_seconds": stage_b.get("elapsed_seconds"),
        "stage_b_steps_per_second": stage_b.get("steps_per_second"),
        "stage_b_cuda_peak_allocated_bytes": stage_b.get("cuda_peak_allocated_bytes"),
        "stage_b_cuda_peak_reserved_bytes": stage_b.get("cuda_peak_reserved_bytes"),
        "alignment_contract_sha256": _alignment_contract_sha256(result),
        "stage_a_layer_pairs_sha256": _stage_a_layer_pairs_sha256(result),
        "stage_b_finetune_policy_sha256": _stage_b_finetune_policy_sha256(result),
        "stage_b_finetune_policy": json.dumps(
            stage_b.get("fine_tuning_policy", {}),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "stage_b_parameter_drift": json.dumps(
            stage_b.get("parameter_drift_from_stage_a", {}),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "result_path": result.get("result_path"),
    }


def evaluate_candidate_promotion(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    minimum_mean_macro_f1_delta: float = 0.005,
    maximum_single_seed_regression: float = 0.01,
    maximum_validation_test_gap_increase: float = 0.01,
) -> dict[str, Any]:
    baseline = {(str(row["view"]), int(row["seed"])): row for row in baseline_rows}
    candidate = {(str(row["view"]), int(row["seed"])): row for row in candidate_rows}
    keys = sorted(set(baseline).intersection(candidate))
    if not keys:
        return {
            "promotion_status": "pending",
            "reason": "no paired (view, seed) results",
            "paired_results": [],
            "gates": {},
        }

    paired = []
    for key in keys:
        base_row = baseline[key]
        candidate_row = candidate[key]
        base_gap = base_row.get("validation_test_f1_gap")
        candidate_gap = candidate_row.get("validation_test_f1_gap")
        paired.append(
            {
                "view": key[0],
                "seed": key[1],
                "macro_f1_delta": float(candidate_row["f1_macro"])
                - float(base_row["f1_macro"]),
                "validation_test_gap_increase": (
                    float(candidate_gap) - float(base_gap)
                    if base_gap is not None and candidate_gap is not None
                    else None
                ),
                "contracts_aligned": bool(
                    candidate_row.get("alignment_contract_sha256")
                    and base_row.get("alignment_contract_sha256")
                    and candidate_row.get("alignment_contract_sha256")
                    == base_row.get("alignment_contract_sha256")
                ),
            }
        )

    f1_deltas = [float(row["macro_f1_delta"]) for row in paired]
    gap_increases = [
        float(row["validation_test_gap_increase"])
        for row in paired
        if row["validation_test_gap_increase"] is not None
    ]
    mean_delta = sum(f1_deltas) / len(f1_deltas)
    gates = {
        "contracts_aligned": all(bool(row["contracts_aligned"]) for row in paired),
        "minimum_mean_macro_f1_delta": mean_delta >= float(minimum_mean_macro_f1_delta),
        "maximum_single_seed_regression": min(f1_deltas)
        >= -float(maximum_single_seed_regression),
        "maximum_validation_test_gap_increase": bool(gap_increases)
        and max(gap_increases) <= float(maximum_validation_test_gap_increase),
    }
    return {
        "promotion_status": "passed" if all(gates.values()) else "rejected",
        "thresholds": {
            "minimum_mean_macro_f1_delta": float(minimum_mean_macro_f1_delta),
            "maximum_single_seed_regression": float(maximum_single_seed_regression),
            "maximum_validation_test_gap_increase": float(
                maximum_validation_test_gap_increase
            ),
        },
        "paired_results": paired,
        "mean_macro_f1_delta": mean_delta,
        "worst_single_seed_delta": min(f1_deltas),
        "maximum_observed_validation_test_gap_increase": (
            max(gap_increases) if gap_increases else None
        ),
        "gates": gates,
    }


def evaluate_candidate_simplification(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    minimum_paired_results: int = 3,
    minimum_mean_macro_f1_delta: float = -0.003,
    maximum_single_seed_regression: float = 0.01,
    maximum_validation_test_gap_increase: float = 0.01,
    maximum_macro_f1_std_increase: float = 0.005,
    minimum_mean_stage_a_speedup: float = 0.03,
) -> dict[str, Any]:
    baseline = {(str(row["view"]), int(row["seed"])): row for row in baseline_rows}
    candidate = {(str(row["view"]), int(row["seed"])): row for row in candidate_rows}
    keys = sorted(set(baseline).intersection(candidate))
    if not keys:
        return {
            "simplification_status": "pending",
            "reason": "no paired (view, seed) results",
            "paired_results": [],
            "gates": {},
        }

    paired: list[dict[str, Any]] = []
    for key in keys:
        base = baseline[key]
        cand = candidate[key]
        base_gap = base.get("validation_test_f1_gap")
        cand_gap = cand.get("validation_test_f1_gap")
        base_elapsed = base.get("stage_a_elapsed_seconds")
        cand_elapsed = cand.get("stage_a_elapsed_seconds")
        speedup = None
        if base_elapsed is not None and cand_elapsed is not None and float(base_elapsed) > 0:
            speedup = (float(base_elapsed) - float(cand_elapsed)) / float(base_elapsed)
        paired.append(
            {
                "view": key[0],
                "seed": key[1],
                "macro_f1_delta": float(cand["f1_macro"]) - float(base["f1_macro"]),
                "validation_test_gap_increase": (
                    float(cand_gap) - float(base_gap)
                    if base_gap is not None and cand_gap is not None
                    else None
                ),
                "stage_a_speedup": speedup,
                "contracts_aligned": bool(
                    cand.get("alignment_contract_sha256")
                    and cand.get("alignment_contract_sha256")
                    == base.get("alignment_contract_sha256")
                ),
            }
        )

    f1_deltas = [float(row["macro_f1_delta"]) for row in paired]
    gap_increases = [
        float(row["validation_test_gap_increase"])
        for row in paired
        if row["validation_test_gap_increase"] is not None
    ]
    speedups = [
        float(row["stage_a_speedup"])
        for row in paired
        if row["stage_a_speedup"] is not None
    ]
    baseline_f1 = pd.Series([float(baseline[key]["f1_macro"]) for key in keys])
    candidate_f1 = pd.Series([float(candidate[key]["f1_macro"]) for key in keys])
    baseline_std = float(baseline_f1.std(ddof=1)) if len(keys) > 1 else 0.0
    candidate_std = float(candidate_f1.std(ddof=1)) if len(keys) > 1 else 0.0
    mean_delta = float(sum(f1_deltas) / len(f1_deltas))
    mean_speedup = float(sum(speedups) / len(speedups)) if speedups else None
    gates = {
        "minimum_paired_results": len(paired) >= int(minimum_paired_results),
        "contracts_aligned": all(bool(row["contracts_aligned"]) for row in paired),
        "minimum_mean_macro_f1_delta": mean_delta
        >= float(minimum_mean_macro_f1_delta),
        "maximum_single_seed_regression": min(f1_deltas)
        >= -float(maximum_single_seed_regression),
        "maximum_validation_test_gap_increase": bool(gap_increases)
        and max(gap_increases) <= float(maximum_validation_test_gap_increase),
        "maximum_macro_f1_std_increase": candidate_std - baseline_std
        <= float(maximum_macro_f1_std_increase),
        "minimum_mean_stage_a_speedup": mean_speedup is not None
        and mean_speedup >= float(minimum_mean_stage_a_speedup),
    }
    status = (
        "pending"
        if len(paired) < int(minimum_paired_results)
        else ("passed" if all(gates.values()) else "rejected")
    )
    return {
        "simplification_status": status,
        "thresholds": {
            "minimum_paired_results": int(minimum_paired_results),
            "minimum_mean_macro_f1_delta": float(minimum_mean_macro_f1_delta),
            "maximum_single_seed_regression": float(maximum_single_seed_regression),
            "maximum_validation_test_gap_increase": float(
                maximum_validation_test_gap_increase
            ),
            "maximum_macro_f1_std_increase": float(maximum_macro_f1_std_increase),
            "minimum_mean_stage_a_speedup": float(minimum_mean_stage_a_speedup),
        },
        "paired_results": paired,
        "mean_macro_f1_delta": mean_delta,
        "worst_single_seed_delta": min(f1_deltas),
        "maximum_observed_validation_test_gap_increase": (
            max(gap_increases) if gap_increases else None
        ),
        "baseline_macro_f1_std": baseline_std,
        "candidate_macro_f1_std": candidate_std,
        "mean_stage_a_speedup": mean_speedup,
        "gates": gates,
    }


def _rows_from_summary(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for stored_row in payload.get("results", []):
        result_path = stored_row.get("result_path")
        if result_path and Path(result_path).is_file():
            result = json.loads(Path(result_path).read_text(encoding="utf-8"))
            rows.append(_result_row(str(stored_row["view"]), int(stored_row["seed"]), result))
        else:
            rows.append(dict(stored_row))
    return rows


def _write_summary(
    run_root: Path,
    rows: list[dict[str, Any]],
    *,
    promotion_baseline_rows: list[dict[str, Any]] | None = None,
    promotion_thresholds: dict[str, float] | None = None,
    simplification_thresholds: dict[str, float] | None = None,
    tested_factor: dict[str, str] | None = None,
) -> None:
    frame = pd.DataFrame(rows).sort_values(["view", "seed"])
    frame.to_csv(run_root / "tls_core_seed_results.csv", index=False, encoding="utf-8-sig")
    aggregate: dict[str, Any] = {}
    for view_id, group in frame.groupby("view", sort=True):
        aggregate[str(view_id)] = {
            "completed_seeds": group["seed"].astype(int).tolist(),
            **{
                metric: {
                    "mean": float(group[metric].mean()),
                    "std": float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0,
                    "min": float(group[metric].min()),
                    "max": float(group[metric].max()),
                }
                for metric in (
                    "accuracy",
                    "f1_macro",
                    "f1_weighted",
                    "precision_macro",
                    "recall_macro",
                    "loss",
                )
            },
        }
        for metric in (
            "stage_a_elapsed_seconds",
            "stage_a_steps_per_second",
            "stage_a_cuda_peak_allocated_bytes",
            "stage_a_cuda_peak_reserved_bytes",
            "stage_b_elapsed_seconds",
            "stage_b_steps_per_second",
            "stage_b_cuda_peak_allocated_bytes",
            "stage_b_cuda_peak_reserved_bytes",
        ):
            if metric in group and group[metric].notna().all():
                aggregate[str(view_id)][metric] = {
                    "mean": float(group[metric].mean()),
                    "std": float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0,
                    "min": float(group[metric].min()),
                    "max": float(group[metric].max()),
                }
    attribution: dict[str, Any] = {}
    for left, right, name in (
        ("D0", "D1", "encoding_and_old_common_surface"),
        ("D1", "D2", "tls_field_completion"),
        ("D2", "D3", "three_added_classes"),
    ):
        if left in aggregate and right in aggregate:
            attribution[name] = {
                metric: aggregate[right][metric]["mean"] - aggregate[left][metric]["mean"]
                for metric in ("accuracy", "f1_macro", "f1_weighted")
            }
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_root": str(run_root.resolve()),
        "results": rows,
        "aggregate": aggregate,
        "attribution_delta": attribution,
        "tested_factor": tested_factor,
    }
    if promotion_baseline_rows is not None:
        payload["promotion"] = evaluate_candidate_promotion(
            promotion_baseline_rows,
            rows,
            **(promotion_thresholds or PROMOTION_DEFAULTS),
        )
        payload["simplification"] = evaluate_candidate_simplification(
            promotion_baseline_rows,
            rows,
            **(simplification_thresholds or SIMPLIFICATION_DEFAULTS),
        )
    (run_root / "tls_core_summary.json").write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _run_stage_a_worker_spec(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    settings = dict(spec["settings"])
    seed = int(spec["seed"])
    view_id = str(spec["view_id"])
    seed_dir = Path(spec["seed_dir"])
    manifest_path = Path(spec["manifest_path"])
    result_path = Path(spec["result_path"])
    attempt = int(spec.get("attempt", 0))
    cfg = sparse.build_sparse_cfg(settings)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heartbeat_path = seed_dir / cfg.phase0_name / "stage_a_heartbeat.json"
    ssl.write_json_atomically(
        heartbeat_path,
        {
            "status": "worker_starting",
            "view_id": view_id,
            "seed": seed,
            "attempt": attempt,
            "timestamp": time.time(),
            "allocated_bytes": 0,
            "reserved_bytes": 0,
        },
    )
    set_seed(seed, deterministic=False)
    print(
        f"[TLS-CORE worker] start view={view_id} seed={seed} "
        f"attempt={attempt} device={device}",
        flush=True,
    )
    with sparse.sparse_model_patch(cfg):
        phase0_cfg = e2e.build_ssl_run_cfg(cfg, enable_embedding_distill=False)
        result = ssl.run_single_experiment(
            cfg.phase0_name,
            None,
            phase0_cfg,
            seed_dir,
            device,
        )
    result["view_id"] = view_id
    result["view_manifest_path"] = str(manifest_path.resolve())
    result["result_path"] = str(result_path.resolve())
    result["worker_attempt"] = attempt
    result_path.write_text(
        json.dumps(to_jsonable(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[TLS-CORE worker] complete view={view_id} seed={seed} attempt={attempt}",
        flush=True,
    )
    return 0


def _latest_complete_stage_a_checkpoint(experiment_dir: Path) -> Path | None:
    candidates = sorted(experiment_dir.glob("*_periodic_epoch_*.pth"))
    return candidates[-1] if candidates else None


def _write_worker_spec(
    path: Path,
    *,
    settings: dict[str, Any],
    seed: int,
    view_id: str,
    seed_dir: Path,
    manifest_path: Path,
    result_path: Path,
    attempt: int,
) -> None:
    ssl.write_json_atomically(
        path,
        {
            "settings": settings,
            "seed": seed,
            "view_id": view_id,
            "seed_dir": str(seed_dir.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "result_path": str(result_path.resolve()),
            "attempt": attempt,
        },
    )


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--stage-a-worker-spec":
        raise SystemExit(_run_stage_a_worker_spec(Path(sys.argv[2])))
    parser = argparse.ArgumentParser(description="Run aligned D0-D3 TLS-core Sparse Full experiments.")
    parser.add_argument("--dataset-name", default="cstnet_tls_1.3_tls_core_v2")
    parser.add_argument("--root-path", type=Path, required=True)
    parser.add_argument("--view-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--views", nargs="+", default=["D0", "D1", "D2", "D3"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--stage-a-epochs", type=int, default=100)
    parser.add_argument("--stage-b-epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs-self", type=int, default=10)
    parser.add_argument("--warmup-epochs-proj", type=int, default=1)
    parser.add_argument("--joint-distill-epochs", type=int, default=80)
    parser.add_argument("--stage-b-head-gate-warmup-epochs", type=int, default=0)
    parser.add_argument("--stage-b-gate-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--stage-b-expert-lr-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--stage-b-shared-embedding-lr-multiplier", type=float, default=1.0
    )
    parser.add_argument("--stage-b-l2-sp-weight", type=float, default=0.0)
    parser.add_argument("--stage-b-shared-l2-sp-weight", type=float, default=0.0)
    parser.add_argument(
        "--stage-b-l2-sp-groups",
        nargs="+",
        default=["ip", "tcp_core", "tcp_options", "tls_record", "tls_handshake"],
    )
    parser.add_argument("--stage-b-route-anchor-weight", type=float, default=0.0)
    parser.add_argument("--stage-b-route-anchor-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--stage-b-record-group-drift-every-n-epochs", type=int, default=5
    )
    parser.add_argument(
        "--eval-every-n-epochs",
        type=int,
        default=5,
        help="run Stage B validation every N epochs",
    )
    parser.add_argument(
        "--stage-a-selection-policy",
        choices=("fixed_last", "legacy_val_f1"),
        default="fixed_last",
    )
    parser.add_argument(
        "--ssl-objective-version",
        default="ssl_fixed_last_flow_presence_v3",
    )
    parser.add_argument(
        "--stage-a-checkpoint-template",
        help="optional frozen Stage A checkpoint path containing {view} and/or {seed}",
    )
    parser.add_argument(
        "--layer-consistency-mode",
        choices=("off", "packet_legacy", "flow_presence"),
        default="flow_presence",
    )
    parser.add_argument("--layer-min-valid-flows", type=int, default=2)
    parser.add_argument(
        "--stage-a-layer-pair",
        action="append",
        type=_parse_layer_pair,
        dest="stage_a_layer_pairs",
        help=(
            "repeatable EXPERT_A,EXPERT_B,WEIGHT"
            "[,MIN_VALID_FLOWS[,PRESENCE_SCOPE[,LOSS_MODE"
            "[,WEIGHT_SCHEDULE[,WARMUP_EPOCHS]]]]]; "
            "omitting it preserves the legacy tcp_core/tls_record pair"
        ),
    )
    parser.add_argument("--enable-stage-diagnostics", action="store_true")
    parser.add_argument("--gradient-diagnostics-every-n-epochs", type=int, default=5)
    parser.add_argument("--gradient-diagnostics-batches", type=int, default=1)
    parser.add_argument("--enable-tcp-anchor-telemetry", action="store_true")
    parser.add_argument("--tcp-anchor-stage-a-weight", type=float, default=0.0)
    parser.add_argument("--tcp-anchor-stage-b-weight", type=float, default=0.0)
    parser.add_argument(
        "--tcp-anchor-loss-mode",
        choices=("ratio", "bounded_share"),
        default="ratio",
    )
    parser.add_argument(
        "--tcp-anchor-telemetry-mode",
        choices=("summary", "full"),
        default="full",
    )
    parser.add_argument("--tcp-anchor-stage-a-start-epoch", type=int, default=1)
    parser.add_argument("--tcp-anchor-stage-b-start-epoch", type=int, default=1)
    parser.add_argument("--tcp-anchor-stage-a-warmup-epochs", type=int, default=1)
    parser.add_argument("--tcp-anchor-stage-b-warmup-epochs", type=int, default=1)
    parser.add_argument(
        "--tcp-anchor-position-bin-edges",
        type=float,
        nargs="+",
        default=[0.0, 0.125, 0.25, 0.5, 1.0],
    )
    parser.add_argument(
        "--tcp-anchor-record-budgets",
        type=float,
        nargs="+",
        default=[1.0, 1.0, 1.0, 1.0],
    )
    parser.add_argument(
        "--tcp-anchor-handshake-budgets",
        type=float,
        nargs="+",
        default=[1.0, 1.0, 1.0, 1.0],
    )
    parser.add_argument(
        "--tcp-anchor-total-budgets",
        type=float,
        nargs="+",
        default=[1.0, 1.0, 1.0, 1.0],
    )
    parser.add_argument("--tcp-anchor-total-weight", type=float, default=1.0)
    parser.add_argument(
        "--ssl-mask-semantics",
        choices=("zero_legacy", "explicit_token"),
        default="zero_legacy",
    )
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--dataset-backend", choices=("csv", "npz", "auto"), default="csv")
    parser.add_argument("--model-ready-cache-path", type=Path)
    parser.add_argument("--model-ready-cache-root", type=Path)
    parser.add_argument(
        "--model-ready-cache-policy",
        choices=("require", "build_if_missing"),
        default="require",
    )
    parser.add_argument("--packet-selection-policy", default="first_n")
    parser.add_argument("--model-ready-num-workers", type=int)
    parser.add_argument("--enable-dynamic-flow-working-set", action="store_true")
    parser.add_argument("--target-packets-per-device-batch", type=int, default=1024)
    parser.add_argument("--target-effective-flows-per-update", type=int, default=32)
    parser.add_argument("--min-physical-flows-per-batch", type=int, default=2)
    parser.add_argument(
        "--stage-a-training-precision",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
    )
    parser.add_argument(
        "--stage-a-optimizer-impl",
        choices=("adamw", "adamw_fused"),
        default="adamw",
    )
    parser.add_argument("--stage-a-augmentation-copy-mode", choices=("full", "selective"), default="full")
    parser.add_argument("--stage-b-profile-warmup-steps", type=int, default=0)
    parser.add_argument("--stage-b-profile-measured-steps", type=int, default=0)
    parser.add_argument("--stage-a-concat-ssl-views", action="store_true")
    parser.add_argument("--stage-a-concat-compact-dispatch", action="store_true")
    parser.add_argument(
        "--enable-sparse-runtime-stats",
        action="store_true",
        help="collect per-forward sparse statistics (diagnostic only; adds CUDA synchronization)",
    )
    parser.add_argument("--disable-sparse-runtime-stats", action="store_true")
    parser.add_argument("--stage-a-telemetry-every-n-epochs", type=int, default=5)
    parser.add_argument("--stage-a-telemetry-batches-per-epoch", type=int, default=1)
    parser.add_argument("--stage-a-empty-cache-every-n-epochs", type=int, default=1)
    parser.add_argument("--stage-a-checkpoint-every-n-epochs", type=int, default=5)
    parser.add_argument("--stage-a-keep-recent-checkpoints", type=int, default=2)
    parser.add_argument("--stage-a-resume-checkpoint-path", type=Path)
    parser.add_argument("--disable-stage-a-memory-guard", action="store_true")
    parser.add_argument("--stage-a-reserved-memory-limit-ratio", type=float, default=0.80)
    parser.add_argument("--stage-a-allocated-memory-limit-ratio", type=float, default=0.70)
    parser.add_argument("--stage-a-memory-growth-warmup-steps", type=int, default=128)
    parser.add_argument("--stage-a-memory-growth-window-steps", type=int, default=256)
    parser.add_argument(
        "--stage-a-max-allocated-growth-bytes",
        type=int,
        default=256 * 1024 * 1024,
    )
    parser.add_argument(
        "--stage-a-max-reserved-growth-bytes",
        type=int,
        default=1024 * 1024 * 1024,
    )
    parser.add_argument(
        "--stage-a-post-cleanup-reserved-limit-bytes",
        type=int,
        default=1024 * 1024 * 1024,
    )
    parser.add_argument("--stage-a-heartbeat-every-n-steps", type=int, default=10)
    parser.add_argument("--disable-stage-a-watchdog", action="store_true")
    parser.add_argument("--stage-a-watchdog-poll-seconds", type=float, default=5.0)
    parser.add_argument(
        "--stage-a-watchdog-no-progress-seconds", type=float, default=120.0
    )
    parser.add_argument("--stage-a-watchdog-grace-seconds", type=float, default=30.0)
    parser.add_argument(
        "--stage-a-risky-checkpoint-every-n-epochs", type=int, default=1
    )
    parser.add_argument(
        "--stage-a-cuda-alloc-conf",
        default=None,
        help=(
            "allocator A/B value inherited by each fresh worker, for example "
            "max_split_size_mb:256,garbage_collection_threshold:0.8"
        ),
    )
    parser.add_argument("--stage-a-batch-stall-factor", type=float, default=10.0)
    parser.add_argument("--stage-a-minimum-stall-seconds", type=float, default=30.0)
    parser.add_argument("--stage-a-profile-warmup-steps", type=int, default=0)
    parser.add_argument("--stage-a-profile-measured-steps", type=int, default=0)
    parser.add_argument("--enable-compact-grouped-dispatch", action="store_true")
    parser.add_argument(
        "--drop-field-name",
        action="append",
        default=[],
        help=(
            "repeatable field name appended to the default drop-field policy; "
            "the resolved list is recorded in every run config"
        ),
    )
    parser.add_argument("--promotion-baseline-summary", type=Path)
    parser.add_argument("--tested-factor-name")
    parser.add_argument("--tested-factor-value")
    parser.add_argument(
        "--minimum-mean-macro-f1-delta",
        type=float,
        default=PROMOTION_DEFAULTS["minimum_mean_macro_f1_delta"],
    )
    parser.add_argument(
        "--maximum-single-seed-regression",
        type=float,
        default=PROMOTION_DEFAULTS["maximum_single_seed_regression"],
    )
    parser.add_argument(
        "--maximum-validation-test-gap-increase",
        type=float,
        default=PROMOTION_DEFAULTS["maximum_validation_test_gap_increase"],
    )
    parser.add_argument(
        "--simplification-minimum-mean-macro-f1-delta",
        type=float,
        default=SIMPLIFICATION_DEFAULTS["minimum_mean_macro_f1_delta"],
    )
    parser.add_argument(
        "--simplification-maximum-macro-f1-std-increase",
        type=float,
        default=SIMPLIFICATION_DEFAULTS["maximum_macro_f1_std_increase"],
    )
    parser.add_argument(
        "--simplification-minimum-stage-a-speedup",
        type=float,
        default=SIMPLIFICATION_DEFAULTS["minimum_mean_stage_a_speedup"],
    )
    args = parser.parse_args()
    if args.stage_a_cuda_alloc_conf:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = str(args.stage_a_cuda_alloc_conf)
    try:
        layer_settings = _resolve_layer_consistency_settings(
            args.layer_consistency_mode,
            args.stage_a_layer_pairs,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (
        args.dataset_backend == "npz"
        and args.model_ready_cache_path is None
        and args.model_ready_cache_root is None
    ):
        parser.error(
            "--model-ready-cache-path or --model-ready-cache-root is required "
            "with --dataset-backend npz"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = args.run_root or (
        args.output_root / args.dataset_name / "tls_core_ablation" / timestamp
    )
    run_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    promotion_baseline_rows = (
        _rows_from_summary(args.promotion_baseline_summary)
        if args.promotion_baseline_summary is not None
        else None
    )
    promotion_thresholds = {
        "minimum_mean_macro_f1_delta": args.minimum_mean_macro_f1_delta,
        "maximum_single_seed_regression": args.maximum_single_seed_regression,
        "maximum_validation_test_gap_increase": args.maximum_validation_test_gap_increase,
    }
    simplification_thresholds = {
        "minimum_paired_results": SIMPLIFICATION_DEFAULTS["minimum_paired_results"],
        "minimum_mean_macro_f1_delta": args.simplification_minimum_mean_macro_f1_delta,
        "maximum_single_seed_regression": args.maximum_single_seed_regression,
        "maximum_validation_test_gap_increase": args.maximum_validation_test_gap_increase,
        "maximum_macro_f1_std_increase": (
            args.simplification_maximum_macro_f1_std_increase
        ),
        "minimum_mean_stage_a_speedup": args.simplification_minimum_stage_a_speedup,
    }
    tested_factor = (
        {"name": args.tested_factor_name, "value": args.tested_factor_value}
        if args.tested_factor_name and args.tested_factor_value
        else None
    )

    for view_id in args.views:
        manifest_path = args.view_dir / f"{view_id}_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("all_gates_pass"):
            raise RuntimeError(f"view {view_id} failed preflight gates: {manifest.get('gates')}")
        training_contract = manifest["fixed_training_contract"]
        for seed in args.seeds:
            stage_a_checkpoint_override = None
            if args.stage_a_checkpoint_template:
                stage_a_checkpoint_override = str(
                    Path(
                        args.stage_a_checkpoint_template.format(
                            view=view_id,
                            seed=seed,
                        )
                    ).resolve()
                )
            seed_dir = run_root / view_id / f"seed_{seed}"
            wrapper_result = seed_dir / "result.json"
            if wrapper_result.exists():
                result = json.loads(wrapper_result.read_text(encoding="utf-8"))
                rows.append(_result_row(view_id, seed, result))
                _write_summary(
                    run_root,
                    rows,
                    promotion_baseline_rows=promotion_baseline_rows,
                    promotion_thresholds=promotion_thresholds,
                    simplification_thresholds=simplification_thresholds,
                    tested_factor=tested_factor,
                )
                continue

            settings = {
                **sparse.USER_SETTINGS,
                "dataset_name": args.dataset_name,
                "root_path": str(args.root_path),
                "output_root": str(args.output_root),
                "phase0_name": f"{view_id.lower()}_sparse_full_seed_{seed}",
                "seed": int(seed),
                "stage_a_epochs": int(args.stage_a_epochs),
                "stage_b_epochs": int(args.stage_b_epochs),
                "warmup_epochs_self": int(args.warmup_epochs_self),
                "warmup_epochs_proj": int(args.warmup_epochs_proj),
                "joint_distill_epochs": int(args.joint_distill_epochs),
                "stage_b_head_gate_warmup_epochs": int(
                    args.stage_b_head_gate_warmup_epochs
                ),
                "stage_b_gate_lr_multiplier": float(
                    args.stage_b_gate_lr_multiplier
                ),
                "stage_b_expert_lr_multiplier": float(
                    args.stage_b_expert_lr_multiplier
                ),
                "stage_b_shared_embedding_lr_multiplier": float(
                    args.stage_b_shared_embedding_lr_multiplier
                ),
                "stage_b_l2_sp_weight": float(args.stage_b_l2_sp_weight),
                "stage_b_shared_l2_sp_weight": float(
                    args.stage_b_shared_l2_sp_weight
                ),
                "stage_b_l2_sp_groups": list(args.stage_b_l2_sp_groups),
                "stage_b_route_anchor_weight": float(
                    args.stage_b_route_anchor_weight
                ),
                "stage_b_route_anchor_tolerance": float(
                    args.stage_b_route_anchor_tolerance
                ),
                "stage_b_record_group_drift_every_n_epochs": int(
                    args.stage_b_record_group_drift_every_n_epochs
                ),
                "eval_every_n_epochs": int(args.eval_every_n_epochs),
                "stage_a_selection_policy": args.stage_a_selection_policy,
                "ssl_objective_version": args.ssl_objective_version,
                "stage_a_checkpoint_override": stage_a_checkpoint_override,
                **layer_settings,
                "layer_min_valid_flows": int(args.layer_min_valid_flows),
                "enable_stage_diagnostics": bool(args.enable_stage_diagnostics),
                "gradient_diagnostics_every_n_epochs": int(
                    args.gradient_diagnostics_every_n_epochs
                ),
                "gradient_diagnostics_batches": int(args.gradient_diagnostics_batches),
                "enable_tcp_anchor_telemetry": bool(args.enable_tcp_anchor_telemetry),
                "tcp_anchor_stage_a_weight": float(args.tcp_anchor_stage_a_weight),
                "tcp_anchor_stage_b_weight": float(args.tcp_anchor_stage_b_weight),
                "tcp_anchor_loss_mode": args.tcp_anchor_loss_mode,
                "tcp_anchor_telemetry_mode": args.tcp_anchor_telemetry_mode,
                "tcp_anchor_stage_a_start_epoch": int(args.tcp_anchor_stage_a_start_epoch),
                "tcp_anchor_stage_b_start_epoch": int(args.tcp_anchor_stage_b_start_epoch),
                "tcp_anchor_stage_a_warmup_epochs": int(args.tcp_anchor_stage_a_warmup_epochs),
                "tcp_anchor_stage_b_warmup_epochs": int(args.tcp_anchor_stage_b_warmup_epochs),
                "tcp_anchor_position_bin_edges": list(args.tcp_anchor_position_bin_edges),
                "tcp_anchor_record_budgets": list(args.tcp_anchor_record_budgets),
                "tcp_anchor_handshake_budgets": list(args.tcp_anchor_handshake_budgets),
                "tcp_anchor_total_budgets": list(args.tcp_anchor_total_budgets),
                "tcp_anchor_total_weight": float(args.tcp_anchor_total_weight),
                "ssl_mask_semantics": args.ssl_mask_semantics,
                "config_path": manifest["field_config_path"],
                "vocab_path_override": manifest["vocab_path"],
                "include_field_names": manifest["include_field_names"],
                "include_label_names": manifest["include_label_names"],
                "dataset_backend": args.dataset_backend,
                "model_ready_cache_path": (
                    str(args.model_ready_cache_path.resolve())
                    if args.model_ready_cache_path is not None
                    else None
                ),
                "model_ready_cache_root": (
                    str(args.model_ready_cache_root.resolve())
                    if args.model_ready_cache_root is not None
                    else None
                ),
                "model_ready_cache_policy": args.model_ready_cache_policy,
                "packet_selection_policy": args.packet_selection_policy,
                "model_ready_num_workers": args.model_ready_num_workers,
                "enable_dynamic_flow_working_set": bool(
                    args.enable_dynamic_flow_working_set
                ),
                "target_packets_per_device_batch": int(
                    args.target_packets_per_device_batch
                ),
                "target_effective_flows_per_update": int(
                    args.target_effective_flows_per_update
                ),
                "min_physical_flows_per_batch": int(
                    args.min_physical_flows_per_batch
                ),
                "stage_a_training_precision": args.stage_a_training_precision,
                "stage_a_optimizer_impl": args.stage_a_optimizer_impl,
                "stage_a_augmentation_copy_mode": args.stage_a_augmentation_copy_mode,
                "stage_b_profile_warmup_steps": args.stage_b_profile_warmup_steps,
                "stage_b_profile_measured_steps": args.stage_b_profile_measured_steps,
                "stage_a_concat_ssl_views": bool(args.stage_a_concat_ssl_views),
                "stage_a_concat_compact_dispatch": bool(
                    args.stage_a_concat_compact_dispatch
                ),
                "sparse_collect_runtime_stats": bool(args.enable_sparse_runtime_stats)
                and not bool(args.disable_sparse_runtime_stats),
                "stage_a_telemetry_every_n_epochs": int(
                    args.stage_a_telemetry_every_n_epochs
                ),
                "stage_a_telemetry_batches_per_epoch": int(
                    args.stage_a_telemetry_batches_per_epoch
                ),
                "stage_a_empty_cache_every_n_epochs": int(
                    args.stage_a_empty_cache_every_n_epochs
                ),
                "stage_a_checkpoint_every_n_epochs": int(
                    min(
                        args.stage_a_checkpoint_every_n_epochs,
                        args.stage_a_risky_checkpoint_every_n_epochs,
                    )
                    if args.stage_a_concat_ssl_views
                    else args.stage_a_checkpoint_every_n_epochs
                ),
                "stage_a_keep_recent_checkpoints": int(
                    args.stage_a_keep_recent_checkpoints
                ),
                "stage_a_resume_checkpoint_path": (
                    str(args.stage_a_resume_checkpoint_path.resolve())
                    if args.stage_a_resume_checkpoint_path is not None
                    else None
                ),
                "stage_a_memory_guard_enabled": not bool(
                    args.disable_stage_a_memory_guard
                ),
                "stage_a_reserved_memory_limit_ratio": float(
                    args.stage_a_reserved_memory_limit_ratio
                ),
                "stage_a_allocated_memory_limit_ratio": float(
                    args.stage_a_allocated_memory_limit_ratio
                ),
                "stage_a_memory_growth_warmup_steps": int(
                    args.stage_a_memory_growth_warmup_steps
                ),
                "stage_a_memory_growth_window_steps": int(
                    args.stage_a_memory_growth_window_steps
                ),
                "stage_a_max_allocated_growth_bytes": int(
                    args.stage_a_max_allocated_growth_bytes
                ),
                "stage_a_max_reserved_growth_bytes": int(
                    args.stage_a_max_reserved_growth_bytes
                ),
                "stage_a_post_cleanup_reserved_limit_bytes": int(
                    args.stage_a_post_cleanup_reserved_limit_bytes
                ),
                "stage_a_heartbeat_every_n_steps": int(
                    args.stage_a_heartbeat_every_n_steps
                ),
                "stage_a_cuda_alloc_conf": os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF"
                ),
                "stage_a_batch_stall_factor": float(
                    args.stage_a_batch_stall_factor
                ),
                "stage_a_minimum_stall_seconds": float(
                    args.stage_a_minimum_stall_seconds
                ),
                "stage_a_profile_warmup_steps": int(args.stage_a_profile_warmup_steps),
                "stage_a_profile_measured_steps": int(args.stage_a_profile_measured_steps),
                "compact_grouped_dispatch": bool(args.enable_compact_grouped_dispatch),
                "enabled_layers": training_contract["enabled_layers"],
                "use_ip_address": bool(training_contract["use_ip_address"]),
                "use_mac_address": bool(training_contract["use_mac_address"]),
                "use_port": bool(training_contract["use_port"]),
                "flow_pool_mode": training_contract["flow_pool_mode"],
                "flow_micro_packets_per_flow": int(training_contract["packets_per_flow"]),
                "flow_macro_flows_per_batch": int(training_contract["flows_per_batch"]),
                "data_quality_audit_path": str(manifest_path.resolve()),
                "require_data_quality_audit": True,
                "require_clean_worktree": bool(args.require_clean),
                "drop_field_names": _merge_drop_field_names(
                    ssl.DEFAULT_DROP_FIELD_NAMES,
                    args.drop_field_name,
                ),
            }
            cfg = sparse.build_sparse_cfg(settings)
            seed_dir.mkdir(parents=True, exist_ok=True)
            (seed_dir / "run_config.json").write_text(
                json.dumps(
                    to_jsonable(
                        {
                            "resolved_config": asdict(cfg),
                            "settings": settings,
                            "view_manifest": manifest,
                            "device": str(device),
                        }
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[TLS-CORE] start view={view_id} seed={seed} device={device}")
            if args.disable_stage_a_watchdog:
                set_seed(seed, deterministic=False)
                with sparse.sparse_model_patch(cfg):
                    phase0_cfg = e2e.build_ssl_run_cfg(
                        cfg, enable_embedding_distill=False
                    )
                    result = ssl.run_single_experiment(
                        cfg.phase0_name,
                        None,
                        phase0_cfg,
                        seed_dir,
                        device,
                    )
                result["view_id"] = view_id
                result["view_manifest_path"] = str(manifest_path.resolve())
                result["result_path"] = str(wrapper_result.resolve())
                result["worker_attempt"] = 0
                wrapper_result.write_text(
                    json.dumps(to_jsonable(result), ensure_ascii=False, indent=2)
                    + "\n",
                    encoding="utf-8",
                )
            else:
                worker_spec = seed_dir / "stage_a_worker_spec.json"
                heartbeat_path = seed_dir / cfg.phase0_name / "stage_a_heartbeat.json"
                watchdog_report = seed_dir / "stage_a_watchdog_report.json"
                worker_settings = dict(settings)
                return_code = 124
                for attempt in range(2):
                    if attempt == 1:
                        checkpoint = _latest_complete_stage_a_checkpoint(
                            seed_dir / cfg.phase0_name
                        )
                        if checkpoint is None:
                            raise RuntimeError(
                                "Stage A watchdog stopped the worker before any complete "
                                "epoch checkpoint was available; refusing unsafe restart"
                            )
                        worker_settings["stage_a_resume_checkpoint_path"] = str(
                            checkpoint.resolve()
                        )
                    _write_worker_spec(
                        worker_spec,
                        settings=worker_settings,
                        seed=seed,
                        view_id=view_id,
                        seed_dir=seed_dir,
                        manifest_path=manifest_path,
                        result_path=wrapper_result,
                        attempt=attempt,
                    )
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--stage-a-worker-spec",
                        str(worker_spec.resolve()),
                    ]
                    return_code = supervise_command(
                        command,
                        heartbeat_path=heartbeat_path,
                        report_path=watchdog_report,
                        heartbeat_required_until_path=(
                            seed_dir / cfg.phase0_name / "selected_stage_a.pth"
                        ),
                        cwd=Path.cwd(),
                        poll_seconds=float(args.stage_a_watchdog_poll_seconds),
                        no_progress_seconds=float(
                            args.stage_a_watchdog_no_progress_seconds
                        ),
                        grace_seconds=float(args.stage_a_watchdog_grace_seconds),
                    )
                    if return_code == 0:
                        break
                    if return_code != 124:
                        guard_report = (
                            seed_dir
                            / cfg.phase0_name
                            / "stage_a_guard_failure.json"
                        )
                        failure_report = (
                            guard_report if guard_report.is_file() else watchdog_report
                        )
                        raise RuntimeError(
                            f"Stage A worker failed with exit code {return_code}; "
                            f"report={failure_report}"
                        )
                if return_code != 0:
                    candidate_failure = seed_dir / "stage_a_candidate_failure.json"
                    ssl.write_json_atomically(
                        candidate_failure,
                        {
                            "status": "failed_after_single_recovery",
                            "view_id": view_id,
                            "seed": seed,
                            "attempts": 2,
                            "watchdog_report": str(watchdog_report.resolve()),
                            "automatic_restart_limit": 1,
                            "automatic_fallback_to_serial_views": False,
                            "recommended_fallback": {
                                "stage_a_concat_ssl_views": False,
                                "stage_a_concat_compact_dispatch": False,
                            },
                            "timestamp": time.time(),
                        },
                    )
                    raise RuntimeError(
                        "Stage A worker exceeded the watchdog limit twice; candidate "
                        "stopped without further restart; "
                        f"report={watchdog_report}; audit={candidate_failure}"
                    )
                if not wrapper_result.is_file():
                    raise RuntimeError(
                        f"Stage A worker exited successfully without result: {wrapper_result}"
                    )
                result = json.loads(wrapper_result.read_text(encoding="utf-8"))
            rows.append(_result_row(view_id, seed, result))
            _write_summary(
                run_root,
                rows,
                promotion_baseline_rows=promotion_baseline_rows,
                promotion_thresholds=promotion_thresholds,
                simplification_thresholds=simplification_thresholds,
                tested_factor=tested_factor,
            )
            sparse.release_phase_memory(f"after_tls_core_{view_id}_seed_{seed}")
            print(
                f"[TLS-CORE] complete view={view_id} seed={seed} "
                f"f1_macro={result['test_metrics']['f1_macro']:.6f}"
            )

    print(f"[TLS-CORE done] {run_root / 'tls_core_summary.json'}")


if __name__ == "__main__":
    main()
