from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import pandas as pd


RUN_ROOT = "./outputs/cstnet_tls_1.3/e2e_run"
RUN_TIMESTAMP = ""  # e.g. "20260601_123000"; empty means latest
LITE_SELECT_MODE = "best_f1"  # best_f1 | fixed_top_m
FIXED_TOP_M = 3


def maybe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    return float(a) / float(b)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pick_run_dir() -> Path:
    root = Path(RUN_ROOT)
    if RUN_TIMESTAMP:
        return root / RUN_TIMESTAMP
    runs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not runs:
        raise FileNotFoundError(f"No run directories under {root}")
    return runs[-1]


def pick_lite_row(lite_csv: Path) -> Dict[str, Any]:
    if not lite_csv.exists():
        return {}
    df = pd.read_csv(lite_csv)
    if df.empty:
        return {}
    if LITE_SELECT_MODE == "fixed_top_m":
        sub = df[df["top_m"] == int(FIXED_TOP_M)]
        if len(sub) > 0:
            return sub.iloc[0].to_dict()
    df2 = df.sort_values("test_f1_macro", ascending=False)
    return df2.iloc[0].to_dict()


def main() -> None:
    run_dir = pick_run_dir()
    phase0 = load_json(run_dir / "phase0_full" / "result.json")
    phase3 = load_json(run_dir / "phase3_distilled" / "result.json")
    lite_row = pick_lite_row(run_dir / "phase4_lite" / "lite_path_summary.csv")

    full_metrics = phase0.get("test_metrics", {})
    dist_metrics = phase3.get("test_metrics", {})
    full_params = (phase0.get("params", {}) or {}).get("total")
    dist_params = (phase3.get("params", {}) or {}).get("total")
    full_flops = (phase0.get("flops_current", {}) or {}).get("forward_flops_per_batch")
    dist_flops = (phase3.get("flops_current", {}) or {}).get("forward_flops_per_batch")

    full_f1 = maybe_float(full_metrics.get("f1_macro"))
    dist_f1 = maybe_float(dist_metrics.get("f1_macro"))
    lite_f1 = maybe_float(lite_row.get("test_f1_macro"))

    summary = {
        "run_dir": str(run_dir),
        "full": {
            "metrics": full_metrics,
            "params_total": maybe_float(full_params),
            "forward_flops_per_batch": maybe_float(full_flops),
            "f1_per_million_params": safe_div(full_f1, safe_div(maybe_float(full_params), 1e6) if maybe_float(full_params) else None),
            "f1_per_gflop": safe_div(full_f1, safe_div(maybe_float(full_flops), 1e9) if maybe_float(full_flops) else None),
        },
        "distilled": {
            "metrics": dist_metrics,
            "params_total": maybe_float(dist_params),
            "forward_flops_per_batch": maybe_float(dist_flops),
            "f1_per_million_params": safe_div(dist_f1, safe_div(maybe_float(dist_params), 1e6) if maybe_float(dist_params) else None),
            "f1_per_gflop": safe_div(dist_f1, safe_div(maybe_float(dist_flops), 1e9) if maybe_float(dist_flops) else None),
        },
        "lite": {
            "selected_top_m": lite_row.get("top_m"),
            "selected_kept_paths": lite_row.get("kept_paths"),
            "metrics": {
                "accuracy": maybe_float(lite_row.get("test_accuracy")),
                "f1_macro": maybe_float(lite_row.get("test_f1_macro")),
                "loss": maybe_float(lite_row.get("test_loss")),
            },
            "params_total": maybe_float(lite_row.get("lite_params_total")),
            "forward_flops_per_batch": maybe_float(lite_row.get("lite_forward_flops_per_batch")),
            "f1_per_million_params": safe_div(
                lite_f1,
                safe_div(maybe_float(lite_row.get("lite_params_total")), 1e6) if maybe_float(lite_row.get("lite_params_total")) else None,
            ),
            "f1_per_gflop": safe_div(
                lite_f1,
                safe_div(maybe_float(lite_row.get("lite_forward_flops_per_batch")), 1e9) if maybe_float(lite_row.get("lite_forward_flops_per_batch")) else None,
            ),
        },
        "comparison": {
            "ratio_distilled_vs_full": {
                "params_total": safe_div(maybe_float(dist_params), maybe_float(full_params)),
                "forward_flops_per_batch": safe_div(maybe_float(dist_flops), maybe_float(full_flops)),
            },
            "metrics_delta_distilled_minus_full": {
                "accuracy": maybe_float(dist_metrics.get("accuracy")) - maybe_float(full_metrics.get("accuracy")) if maybe_float(dist_metrics.get("accuracy")) is not None and maybe_float(full_metrics.get("accuracy")) is not None else None,
                "f1_macro": dist_f1 - full_f1 if dist_f1 is not None and full_f1 is not None else None,
                "loss": maybe_float(dist_metrics.get("loss")) - maybe_float(full_metrics.get("loss")) if maybe_float(dist_metrics.get("loss")) is not None and maybe_float(full_metrics.get("loss")) is not None else None,
            },
            "metrics_delta_lite_minus_distilled": {
                "accuracy": maybe_float(lite_row.get("test_accuracy")) - maybe_float(dist_metrics.get("accuracy")) if maybe_float(lite_row.get("test_accuracy")) is not None and maybe_float(dist_metrics.get("accuracy")) is not None else None,
                "f1_macro": lite_f1 - dist_f1 if lite_f1 is not None and dist_f1 is not None else None,
                "loss": maybe_float(lite_row.get("test_loss")) - maybe_float(dist_metrics.get("loss")) if maybe_float(lite_row.get("test_loss")) is not None and maybe_float(dist_metrics.get("loss")) is not None else None,
            },
            "ratio_lite_vs_distilled": {
                "params_total": safe_div(maybe_float(lite_row.get("lite_params_total")), maybe_float(dist_params)),
                "forward_flops_per_batch": safe_div(maybe_float(lite_row.get("lite_forward_flops_per_batch")), maybe_float(dist_flops)),
            },
            "ratio_lite_vs_full": {
                "params_total": safe_div(maybe_float(lite_row.get("lite_params_total")), maybe_float(full_params)),
                "forward_flops_per_batch": safe_div(maybe_float(lite_row.get("lite_forward_flops_per_batch")), maybe_float(full_flops)),
            },
        },
    }

    (run_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    rows: List[Dict[str, Any]] = [
        {
            "model": "full",
            "accuracy": maybe_float(summary["full"]["metrics"].get("accuracy")),
            "f1_macro": maybe_float(summary["full"]["metrics"].get("f1_macro")),
            "loss": maybe_float(summary["full"]["metrics"].get("loss")),
            "params_total": maybe_float(summary["full"]["params_total"]),
            "forward_flops_per_batch": maybe_float(summary["full"]["forward_flops_per_batch"]),
            "f1_per_million_params": maybe_float(summary["full"]["f1_per_million_params"]),
            "f1_per_gflop": maybe_float(summary["full"]["f1_per_gflop"]),
        },
        {
            "model": "distilled",
            "accuracy": maybe_float(summary["distilled"]["metrics"].get("accuracy")),
            "f1_macro": maybe_float(summary["distilled"]["metrics"].get("f1_macro")),
            "loss": maybe_float(summary["distilled"]["metrics"].get("loss")),
            "params_total": maybe_float(summary["distilled"]["params_total"]),
            "forward_flops_per_batch": maybe_float(summary["distilled"]["forward_flops_per_batch"]),
            "f1_per_million_params": maybe_float(summary["distilled"]["f1_per_million_params"]),
            "f1_per_gflop": maybe_float(summary["distilled"]["f1_per_gflop"]),
        },
        {
            "model": "lite",
            "accuracy": maybe_float(summary["lite"]["metrics"].get("accuracy")),
            "f1_macro": maybe_float(summary["lite"]["metrics"].get("f1_macro")),
            "loss": maybe_float(summary["lite"]["metrics"].get("loss")),
            "params_total": None,
            "forward_flops_per_batch": None,
            "f1_per_million_params": None,
            "f1_per_gflop": None,
        },
    ]
    pd.DataFrame(rows).to_csv(run_dir / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[done] summary written: {run_dir / 'comparison_summary.json'}")


if __name__ == "__main__":
    main()
