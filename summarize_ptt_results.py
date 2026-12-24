from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import argparse
import csv


DATASETS = ["CSTNET-TLS1.3", "CipherSpectrum"]
DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent.parent / "Res" / "PTT"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "docs"


@dataclass(frozen=True)
class DatasetPaths:
    dataset: str
    root: Path

    @property
    def e2e_dir(self) -> Path:
        return self.root / "sparse_e2e_full_pipeline"

    @property
    def ablation_dir(self) -> Path:
        return self.root / "ablation_sparse_ptt_minimal"

    @property
    def comparison_csv(self) -> Path:
        return self.e2e_dir / "comparison_summary.csv"

    @property
    def cpu_csv(self) -> Path:
        return self.e2e_dir / "cpu_sparse_moe_benchmark" / "cpu_sparse_e2e_summary.csv"

    @property
    def lite_csv(self) -> Path:
        return self.e2e_dir / "sparse_lite_summary_all.csv"

    @property
    def ablation_csv(self) -> Path:
        standardized = self.ablation_dir / "ablation_summary_standardized.csv"
        if standardized.exists():
            return standardized
        return self.ablation_dir / "ablation_summary.csv"

    @property
    def lambda_csv(self) -> Optional[Path]:
        standardized = self.ablation_dir / "ablation_summary_standardized_lambda.csv"
        if standardized.exists():
            return standardized
        fallback = self.ablation_dir / "ablation_summary_lambda.csv"
        if fallback.exists():
            return fallback
        return None


Row = Dict[str, Any]
Table = List[Row]


def read_csv_rows(path: Path) -> Table:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def add_dataset(rows: Table, dataset: str, source_path: Path) -> Table:
    out: Table = []
    for row in rows:
        new = dict(row)
        new = {"dataset": dataset, **new}
        new["source_path"] = str(source_path)
        out.append(new)
    return out


def is_blank(value: Any) -> bool:
    return value is None or str(value).strip() == "" or str(value).strip().lower() in {"nan", "none", "null"}


def as_float(value: Any) -> Optional[float]:
    if is_blank(value):
        return None
    try:
        return float(value)
    except Exception:
        return None


def safe_div(num: Any, den: Any) -> Optional[float]:
    num_f = as_float(num)
    den_f = as_float(den)
    if num_f is None or den_f is None or den_f == 0:
        return None
    return num_f / den_f


def set_if_missing(row: Row, key: str, value: Any) -> None:
    if is_blank(row.get(key)) and not is_blank(value):
        row[key] = value


def normalize_main_results(comp: Table, cpu: Table) -> Table:
    if not comp:
        return []
    cpu_map: Dict[str, Row] = {}
    for row in cpu:
        model = str(row.get("model", "")).replace("_cpu", "")
        cpu_map[model] = row

    out: Table = []
    for row in comp:
        new = dict(row)
        if "dense_equivalent_flops_per_batch" not in new:
            new["dense_equivalent_flops_per_batch"] = new.get("forward_flops_per_batch", "")
        if "effective_sparse_flops_per_batch" not in new:
            new["effective_sparse_flops_per_batch"] = ""
        if "active_sample_ratio_mean" not in new:
            new["active_sample_ratio_mean"] = ""
        if "f1_per_effective_gflop" not in new:
            new["f1_per_effective_gflop"] = ""

        cpu_row = cpu_map.get(str(new.get("model", "")))
        if cpu_row is not None:
            set_if_missing(new, "effective_sparse_flops_per_batch", cpu_row.get("effective_sparse_flops_per_batch"))
            set_if_missing(new, "active_sample_ratio_mean", cpu_row.get("active_sample_ratio_mean"))

        if is_blank(new.get("f1_per_effective_gflop")):
            eff_gflops = safe_div(new.get("effective_sparse_flops_per_batch"), 1e9)
            val = safe_div(new.get("f1_macro"), eff_gflops)
            if val is not None:
                new["f1_per_effective_gflop"] = val
        out.append(new)

    model_order = {"sparse_full": 0, "sparse_distilled": 1, "sparse_lite": 2}
    out.sort(key=lambda r: (str(r.get("dataset", "")), model_order.get(str(r.get("model", "")), 99)))
    return out


def normalize_lite_variants(rows: Table) -> Table:
    out: Table = []
    for row in rows:
        new = dict(row)
        rename_map = {
            "test_accuracy": "accuracy",
            "test_f1_macro": "f1_macro",
            "test_loss": "loss",
            "deploy_params_total": "params_total",
            "deploy_forward_flops_per_batch": "forward_flops_per_batch",
        }
        for old, new_key in rename_map.items():
            if new_key not in new or is_blank(new.get(new_key)):
                if old in new:
                    new[new_key] = new.get(old)
        if "model" not in new:
            new["model"] = "sparse_lite"
        out.append(new)
    return out


def combine_existing(paths: Iterable[DatasetPaths]) -> Dict[str, Table]:
    tables: Dict[str, Table] = {
        "main_results": [],
        "cpu_efficiency": [],
        "lite_variants": [],
        "key_ablation": [],
        "lambda_refine": [],
    }
    for dpaths in paths:
        cpu = add_dataset(read_csv_rows(dpaths.cpu_csv), dpaths.dataset, dpaths.cpu_csv)
        comp = add_dataset(read_csv_rows(dpaths.comparison_csv), dpaths.dataset, dpaths.comparison_csv)
        tables["main_results"].extend(normalize_main_results(comp, cpu))
        tables["cpu_efficiency"].extend(cpu)

        lite = add_dataset(read_csv_rows(dpaths.lite_csv), dpaths.dataset, dpaths.lite_csv)
        tables["lite_variants"].extend(normalize_lite_variants(lite))

        ablation = add_dataset(read_csv_rows(dpaths.ablation_csv), dpaths.dataset, dpaths.ablation_csv)
        tables["key_ablation"].extend(ablation)

        lambda_path = dpaths.lambda_csv
        if lambda_path is not None:
            lamb = add_dataset(read_csv_rows(lambda_path), dpaths.dataset, lambda_path)
            tables["lambda_refine"].extend(lamb)
    return tables


def filter_group(rows: Table, group_names: Iterable[str]) -> Table:
    groups = set(group_names)
    return [row for row in rows if row.get("group") in groups]


def ordered_columns(rows: Table, preferred: Optional[List[str]] = None) -> List[str]:
    preferred = preferred or []
    keys: List[str] = []
    seen = set()
    for key in preferred:
        seen.add(key)
        keys.append(key)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def write_csv_rows(path: Path, rows: Table, preferred_cols: Optional[List[str]] = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ordered_columns(rows, preferred_cols)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(tables: Dict[str, Table], output_dir: Path) -> Dict[str, Path]:
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    derived = dict(tables)
    key = tables.get("key_ablation", [])
    derived["projection_init"] = filter_group(key, ["projection_init"])
    derived["ptgd_strategy"] = filter_group(key, ["ptgd_strategy"])
    derived["kd_ablation"] = filter_group(key, ["lite_kd"])
    derived["width_pareto"] = filter_group(key, ["width_pareto", "width_d20_repeats"])
    derived["topk_sweep"] = filter_group(key, ["topk_sweep"])
    derived["random_topk_sweep"] = filter_group(key, ["random_topk_sweep"])
    if not tables.get("lambda_refine"):
        derived.pop("lambda_refine", None)

    preferred = [
        "dataset",
        "group",
        "case_name",
        "status",
        "model",
        "lite_variant_name",
        "topk_per_expert",
        "accuracy",
        "f1_macro",
        "loss",
        "params_total",
        "forward_flops_per_batch",
        "dense_equivalent_flops_per_batch",
        "effective_sparse_flops_per_batch",
        "f1_per_million_params",
        "f1_per_gflop",
        "f1_per_effective_gflop",
    ]
    written: Dict[str, Path] = {}
    for name, rows in derived.items():
        if not rows:
            continue
        path = table_dir / f"{name}.csv"
        write_csv_rows(path, rows, preferred)
        written[name] = path
    return written


def fmt_num(value: Any, digits: int = 4) -> str:
    val = as_float(value)
    if val is None:
        return ""
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    return f"{val:.{digits}f}"


def fmt_gflops(value: Any) -> str:
    val = as_float(value)
    if val is None:
        return ""
    return f"{val / 1e9:.3f}"


def fmt_params_m(value: Any) -> str:
    val = as_float(value)
    if val is None:
        return ""
    return f"{val / 1e6:.3f}"


def markdown_table(rows: Table, columns: List[str], labels: Optional[Dict[str, str]] = None, max_rows: int = 20) -> str:
    if not rows:
        return "_No data found._"
    labels = labels or {}
    header = [labels.get(c, c) for c in columns]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:max_rows]:
        vals: List[str] = []
        for col in columns:
            value = row.get(col, "")
            if col in {
                "f1_macro",
                "accuracy",
                "loss",
                "f1_delta",
                "param_ratio",
                "dense_ratio",
                "eff_ratio",
                "speedup_vs_full",
                "best_f1_macro",
                "mean_f1_macro",
                "std_f1_macro",
                "random_f1_macro",
                "projection_f1_macro",
                "ngi_f1_macro",
                "random_mean_f1_macro",
                "f1_per_million_params",
                "f1_per_gflop",
                "f1_per_effective_gflop",
                "latency_p50_ms",
                "latency_p95_ms",
                "throughput_flows_per_sec",
            }:
                vals.append(fmt_num(value))
            elif "flops" in col:
                vals.append(fmt_gflops(value))
            elif "params" in col:
                vals.append(fmt_params_m(value))
            else:
                vals.append("" if is_blank(value) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def best_lite_rows(rows: Table) -> Table:
    best: Table = []
    by_dataset: Dict[str, Table] = {}
    for row in rows:
        by_dataset.setdefault(str(row.get("dataset", "")), []).append(row)
    for dataset_rows in by_dataset.values():
        valid = [r for r in dataset_rows if as_float(r.get("f1_macro")) is not None]
        if valid:
            best.append(max(valid, key=lambda r: as_float(r.get("f1_macro")) or -1.0))
    return best


def ablation_inventory(rows: Table) -> Table:
    counts: Dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("dataset", "")), str(row.get("group", "")))
        counts[key] = counts.get(key, 0) + 1
    return [{"dataset": k[0], "group": k[1], "rows": v} for k, v in sorted(counts.items())]


def topk_sort_key(row: Row) -> tuple[str, int]:
    dataset = str(row.get("dataset", ""))
    raw = str(row.get("topk_per_expert", "")).strip().lower()
    if raw in {"all", "full", "max"}:
        return dataset, 1_000_000
    try:
        return dataset, int(float(raw))
    except Exception:
        return dataset, 999_999


def topk_lite_rows(rows: Table) -> Table:
    out = [
        row
        for row in rows
        if row.get("group") == "topk_sweep" and row.get("model") == "sparse_lite"
    ]
    return sorted(out, key=topk_sort_key)


def topk_best_balanced_rows(rows: Table) -> Table:
    """Pick a compact paper-friendly TopK recommendation per dataset.

    We prefer K=10 when available because current experiments show it gives a
    strong cross-dataset accuracy/efficiency trade-off. If absent, use best F1.
    """
    lite_rows = topk_lite_rows(rows)
    by_dataset: Dict[str, Table] = {}
    for row in lite_rows:
        by_dataset.setdefault(str(row.get("dataset", "")), []).append(row)
    picked: Table = []
    for dataset_rows in by_dataset.values():
        k10 = [r for r in dataset_rows if str(r.get("topk_per_expert", "")).strip() == "10"]
        if k10:
            picked.append(k10[0])
            continue
        valid = [r for r in dataset_rows if as_float(r.get("f1_macro")) is not None]
        if valid:
            picked.append(max(valid, key=lambda r: as_float(r.get("f1_macro")) or -1.0))
    return picked


def topk_ngi_vs_random_rows(rows: Table) -> Table:
    ngi_rows = [row for row in rows if row.get("group") == "topk_sweep"]
    random_rows = [row for row in rows if row.get("group") == "random_topk_sweep"]
    out: Table = []
    for dataset in datasets_in([*ngi_rows, *random_rows]):
        for model in ["sparse_distilled", "sparse_lite"]:
            random_ks = sorted({
                str(row.get("topk_per_expert", ""))
                for row in random_rows
                if row.get("dataset") == dataset and row.get("model") == model
            }, key=lambda x: int(float(x)) if x.replace(".", "", 1).isdigit() else 999999)
            for topk in random_ks:
                ngi = next(
                    (
                        row for row in ngi_rows
                        if row.get("dataset") == dataset
                        and row.get("model") == model
                        and str(row.get("topk_per_expert", "")) == topk
                    ),
                    None,
                )
                random_group = [
                    row for row in random_rows
                    if row.get("dataset") == dataset
                    and row.get("model") == model
                    and str(row.get("topk_per_expert", "")) == topk
                ]
                random_f1 = [as_float(row.get("f1_macro")) for row in random_group]
                random_f1 = [v for v in random_f1 if v is not None]
                if ngi is None or not random_f1:
                    continue
                ngi_f1 = as_float(ngi.get("f1_macro"))
                random_mean = sum(random_f1) / len(random_f1)
                out.append({
                    "dataset": dataset,
                    "topk_per_expert": topk,
                    "model": model,
                    "ngi_f1_macro": ngi_f1,
                    "random_mean_f1_macro": random_mean,
                    "f1_delta": None if ngi_f1 is None else ngi_f1 - random_mean,
                    "random_trials": len(random_f1),
                })
    return out


def model_row(rows: Table, dataset: str, model: str) -> Optional[Row]:
    for row in rows:
        if row.get("dataset") == dataset and row.get("model") == model:
            return row
    return None


def datasets_in(rows: Table) -> List[str]:
    return sorted({str(row.get("dataset", "")) for row in rows if not is_blank(row.get("dataset"))})


def transition_rows(main: Table) -> Table:
    out: Table = []
    transitions = [
        ("Full -> Distilled", "sparse_full", "sparse_distilled"),
        ("Full -> Lite", "sparse_full", "sparse_lite"),
        ("Distilled -> Lite", "sparse_distilled", "sparse_lite"),
    ]
    for dataset in datasets_in(main):
        for label, src_name, dst_name in transitions:
            src = model_row(main, dataset, src_name)
            dst = model_row(main, dataset, dst_name)
            if src is None or dst is None:
                continue
            src_f1 = as_float(src.get("f1_macro"))
            dst_f1 = as_float(dst.get("f1_macro"))
            f1_delta = None if src_f1 is None or dst_f1 is None else dst_f1 - src_f1
            out.append({
                "dataset": dataset,
                "transition": label,
                "f1_delta": f1_delta,
                "param_ratio": safe_div(dst.get("params_total"), src.get("params_total")),
                "dense_ratio": safe_div(dst.get("dense_equivalent_flops_per_batch"), src.get("dense_equivalent_flops_per_batch")),
                "eff_ratio": safe_div(dst.get("effective_sparse_flops_per_batch"), src.get("effective_sparse_flops_per_batch")),
            })
    return out


def cpu_speedup_rows(cpu: Table) -> Table:
    out: Table = []
    for dataset in datasets_in(cpu):
        full = model_row(cpu, dataset, "sparse_full_cpu")
        dist = model_row(cpu, dataset, "sparse_distilled_cpu")
        lite = model_row(cpu, dataset, "sparse_lite_cpu")
        if full is None:
            continue
        for target_name, label in [("sparse_distilled_cpu", "Full -> Distilled"), ("sparse_lite_cpu", "Full -> Lite")]:
            target = dist if target_name == "sparse_distilled_cpu" else lite
            if target is None:
                continue
            out.append({
                "dataset": dataset,
                "transition": label,
                "latency_p50_ms": target.get("latency_p50_ms"),
                "speedup_vs_full": safe_div(full.get("latency_p50_ms"), target.get("latency_p50_ms")),
                "throughput_flows_per_sec": target.get("throughput_flows_per_sec"),
            })
    return out


def projection_highlight_rows(rows: Table) -> Table:
    out: Table = []
    for dataset in datasets_in(rows):
        dist_random = next((r for r in rows if r.get("dataset") == dataset and r.get("case_name") == "distilled_init_random"), None)
        dist_proj = next((r for r in rows if r.get("dataset") == dataset and r.get("case_name") == "distilled_init_full_channel_projection"), None)
        lite_random = next((r for r in rows if r.get("dataset") == dataset and r.get("case_name") == "lite_init_random"), None)
        lite_proj = next((r for r in rows if r.get("dataset") == dataset and r.get("case_name") == "lite_init_distilled_channel_projection"), None)
        pairs = [
            ("Full -> Distilled", dist_random, dist_proj),
            ("Distilled -> Lite", lite_random, lite_proj),
        ]
        for stage, baseline, projected in pairs:
            if baseline is None or projected is None:
                continue
            base_f1 = as_float(baseline.get("f1_macro"))
            proj_f1 = as_float(projected.get("f1_macro"))
            out.append({
                "dataset": dataset,
                "stage": stage,
                "random_f1_macro": base_f1,
                "projection_f1_macro": proj_f1,
                "f1_delta": None if base_f1 is None or proj_f1 is None else proj_f1 - base_f1,
            })
    return out


def kd_highlight_rows(rows: Table) -> Table:
    wanted = ["ce_only", "ce_logits", "ce_embedding", "ce_logits_embedding"]
    out = [r for r in rows if r.get("case_name") in wanted]
    return sorted(out, key=lambda r: (str(r.get("dataset", "")), wanted.index(str(r.get("case_name", "")))))


def width_highlight_rows(rows: Table) -> Table:
    out = [r for r in rows if str(r.get("case_name", "")).startswith("width_d") and "repeat" not in str(r.get("case_name", ""))]
    return sorted(out, key=lambda r: (str(r.get("dataset", "")), as_float(r.get("d_lite")) or 0.0))


def ptgd_strategy_highlight_rows(rows: Table) -> Table:
    out: Table = []
    for dataset in datasets_in(rows):
        for model in ["sparse_distilled", "sparse_lite"]:
            ngi = [r for r in rows if r.get("dataset") == dataset and r.get("model") == model and str(r.get("ptgd_strategy", "")) == "ngi_ptgd"]
            randoms = [
                r for r in rows
                if r.get("dataset") == dataset
                and r.get("model") == model
                and str(r.get("ptgd_strategy", "")).startswith("random_ptgd")
            ]
            random_f1 = [as_float(r.get("f1_macro")) for r in randoms]
            random_f1 = [v for v in random_f1 if v is not None]
            if not ngi and not random_f1:
                continue
            ngi_f1 = as_float(ngi[0].get("f1_macro")) if ngi else None
            mean_random = sum(random_f1) / len(random_f1) if random_f1 else None
            out.append({
                "dataset": dataset,
                "model": model,
                "ngi_f1_macro": ngi_f1,
                "random_mean_f1_macro": mean_random,
                "f1_delta": None if ngi_f1 is None or mean_random is None else ngi_f1 - mean_random,
                "random_trials": len(random_f1),
            })
    return out


def relative_or_absolute(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except Exception:
        return str(path)


def generate_markdown(tables: Dict[str, Table], written: Dict[str, Path], output_dir: Path, results_root: Path) -> Path:
    main = tables.get("main_results", [])
    cpu = tables.get("cpu_efficiency", [])
    lite = tables.get("lite_variants", [])
    key = tables.get("key_ablation", [])
    projection = filter_group(key, ["projection_init"])
    ptgd_strategy = filter_group(key, ["ptgd_strategy"])
    kd = filter_group(key, ["lite_kd"])
    width = filter_group(key, ["width_pareto", "width_d20_repeats"])
    lambda_refine = tables.get("lambda_refine", [])
    random_topk = filter_group(key, ["random_topk_sweep"])

    lines: List[str] = [
        "# PTT Result Summary",
        "",
        f"Results root: `{results_root}`",
        "",
        "This summary follows the main model line in `docs/main_model_description.md`:",
        "",
        "```text",
        "Sparse PTT-Full -> NGI-guided PTG-d + channel projection -> Sparse PTT-Distilled -> channel projection + width compression -> Sparse PTT-Lite",
        "```",
        "",
        "## Key Findings",
        "",
        "- The current strongest main line is **Sparse PTT-Full -> Sparse PTT-Distilled -> Sparse PTT-Lite**, where PTG-d reduces protocol-tree complexity and Lite further compresses hidden width.",
        "- The largest compression source is **NGI-guided PTG-d plus width compression**; embedding KD is an optional training regularizer rather than a parameter/FLOPs compression mechanism.",
        "- **Channel projection initialization** is the most important stability mechanism for the compressed models, especially for Distilled -> Lite.",
        "- Sparse execution gives the deployment advantage: effective FLOPs and CPU p50 latency drop sharply from Full to Distilled/Lite while retaining high Macro-F1.",
        "- The latest TopK+k sweep suggests `K=10` as the balanced paper-facing setting, `K=5` as the compact setting, and `K=all` as the high-performance upper bound.",
        "",
        "## Main E2E Results",
        "",
        markdown_table(
            main,
            [
                "dataset",
                "model",
                "lite_variant_name",
                "accuracy",
                "f1_macro",
                "params_total",
                "dense_equivalent_flops_per_batch",
                "effective_sparse_flops_per_batch",
                "f1_per_effective_gflop",
            ],
            {
                "params_total": "Params (M)",
                "dense_equivalent_flops_per_batch": "Dense GFLOPs/batch",
                "effective_sparse_flops_per_batch": "Effective GFLOPs/batch",
            },
            max_rows=50,
        ),
        "",
        "## Compression Path Analysis",
        "",
        "The following table measures how much each transition changes accuracy-oriented quality and resource usage. Negative F1 deltas mean the compressed model is below its source model; smaller ratios mean stronger compression.",
        "",
        markdown_table(
            transition_rows(main),
            ["dataset", "transition", "f1_delta", "param_ratio", "dense_ratio", "eff_ratio"],
            {
                "f1_delta": "Delta F1",
                "param_ratio": "Param Ratio",
                "dense_ratio": "Dense FLOPs Ratio",
                "eff_ratio": "Effective FLOPs Ratio",
            },
            max_rows=50,
        ),
        "",
        "## CPU Efficiency",
        "",
        markdown_table(
            cpu,
            [
                "dataset",
                "model",
                "f1_macro",
                "params_total",
                "effective_sparse_flops_per_batch",
                "latency_p50_ms",
                "latency_p95_ms",
                "throughput_flows_per_sec",
            ],
            {
                "params_total": "Params (M)",
                "effective_sparse_flops_per_batch": "Effective GFLOPs/batch",
                "latency_p50_ms": "p50 ms",
                "latency_p95_ms": "p95 ms",
                "throughput_flows_per_sec": "Flows/s",
            },
            max_rows=50,
        ),
        "",
        "Full-model CPU latency is the practical deployment bottleneck. The compressed models provide the following p50 latency speedups relative to Sparse PTT-Full on the same dataset.",
        "",
        markdown_table(
            cpu_speedup_rows(cpu),
            ["dataset", "transition", "latency_p50_ms", "speedup_vs_full", "throughput_flows_per_sec"],
            {
                "latency_p50_ms": "Target p50 ms",
                "speedup_vs_full": "p50 Speedup vs Full",
                "throughput_flows_per_sec": "Target Flows/s",
            },
            max_rows=20,
        ),
        "",
    ]

    if lite:
        lines.extend([
            "## Lite Variants",
            "",
            "The E2E default Lite variant is used in the main table. The best available Lite row per dataset is listed below for deployment-oriented selection.",
            "",
            markdown_table(
                best_lite_rows(lite),
                [
                    "dataset",
                    "lite_variant_name",
                    "d_lite",
                    "lambda_emb",
                    "accuracy",
                    "f1_macro",
                    "params_total",
                    "forward_flops_per_batch",
                    "f1_per_gflop",
                ],
                {
                    "params_total": "Params (M)",
                    "forward_flops_per_batch": "Dense GFLOPs/batch",
                },
                max_rows=20,
            ),
            "",
        ])

    topk_rows = topk_lite_rows(key)
    if topk_rows:
        lines.extend([
            "## TopK+k Sensitivity",
            "",
            "TopK+k controls the semantic field budget retained in each expert. Larger K values preserve more protocol fields and usually improve Macro-F1, while increasing message-passing FLOPs much more than parameter count.",
            "",
            markdown_table(
                topk_rows,
                [
                    "dataset",
                    "topk_per_expert",
                    "accuracy",
                    "f1_macro",
                    "params_total",
                    "effective_sparse_flops_per_batch",
                    "f1_per_effective_gflop",
                ],
                {
                    "topk_per_expert": "K",
                    "params_total": "Params (M)",
                    "effective_sparse_flops_per_batch": "Effective GFLOPs/batch",
                },
                max_rows=50,
            ),
            "",
            "Recommended main setting from the current sweep:",
            "",
            markdown_table(
                topk_best_balanced_rows(key),
                [
                    "dataset",
                    "topk_per_expert",
                    "accuracy",
                    "f1_macro",
                    "params_total",
                    "effective_sparse_flops_per_batch",
                    "f1_per_effective_gflop",
                ],
                {
                    "topk_per_expert": "Recommended K",
                    "params_total": "Params (M)",
                    "effective_sparse_flops_per_batch": "Effective GFLOPs/batch",
                },
                max_rows=20,
            ),
            "",
            "Interpretation:",
            "",
            "- `K=5` is a compact setting inherited from the original E2E default.",
            "- `K=10` is the current recommended balanced/main setting across CSTNET-TLS1.3 and CipherSpectrum.",
            "- `K=all` serves as a high-performance upper bound but costs substantially more effective FLOPs.",
            "",
        ])

    if projection or ptgd_strategy or random_topk or kd or width or lambda_refine:
        lines.extend([
            "## Ablation Highlights",
            "",
            "This section condenses the most important ablation evidence from `docs/tables` into paper-facing takeaways.",
            "",
        ])

    if projection:
        lines.extend([
            "### Projection Initialization",
            "",
            "Projection-based initialization transfers useful teacher channels into the compressed student before training. This is especially decisive for Distilled -> Lite, where random initialization can lose a large amount of Macro-F1.",
            "",
            markdown_table(
                projection_highlight_rows(projection),
                ["dataset", "stage", "random_f1_macro", "projection_f1_macro", "f1_delta"],
                {
                    "random_f1_macro": "Random Init F1",
                    "projection_f1_macro": "Projection Init F1",
                    "f1_delta": "Projection Gain",
                },
                max_rows=20,
            ),
            "",
        ])

    if random_topk:
        lines.extend([
            "### Same-K NGI vs Random TopK+k",
            "",
            "This is the fairest direct test of NGI field selection: for each K, random PTG-d uses the same per-expert real-node budget as the NGI TopK+k spec.",
            "",
            markdown_table(
                topk_ngi_vs_random_rows(key),
                ["dataset", "topk_per_expert", "model", "ngi_f1_macro", "random_mean_f1_macro", "f1_delta", "random_trials"],
                {
                    "topk_per_expert": "K",
                    "ngi_f1_macro": "NGI F1",
                    "random_mean_f1_macro": "Random Same-K Mean F1",
                    "f1_delta": "NGI - Random",
                },
                max_rows=50,
            ),
            "",
            "Interpretation:",
            "",
            "- On CipherSpectrum, single-seed same-K random can match or slightly exceed NGI at the Distilled stage, so the evidence should not be overstated as NGI always dominating random at every budget.",
            "- The strongest same-K NGI advantage appears at `K=10` for Sparse PTT-Lite, where NGI preserves substantially more Macro-F1 after width compression.",
            "- At `K=5`, NGI is also an efficiency-oriented structure distillation strategy. On CSTNET-TLS1.3 it improves both F1 and F1/effective-GFLOP over random PTG-d; on CipherSpectrum it gives comparable Lite F1 with lower effective FLOPs than the same-budget random PTG-d baseline.",
            "- This suggests NGI is most useful as a semantics-preserving and efficiency-aware field selector for the final compressed Lite model, while additional random seeds are still useful for estimating variance.",
            "",
        ])

    if ptgd_strategy:
        lines.extend([
            "### NGI PTG-d vs Random PTG-d",
            "",
            "NGI-guided PTG-d is compared against random PTG-d baselines. On CSTNET-TLS1.3, NGI clearly outperforms random pruning while also using slightly fewer effective FLOPs, so it improves both raw F1 and resource-normalized efficiency. On CipherSpectrum, the K=5 random baseline is competitive in raw F1, but NGI still uses fewer effective FLOPs and therefore has better F1/effective-GFLOP efficiency. This motivates reporting both raw performance and resource-normalized efficiency instead of relying on a single field budget.",
            "",
            markdown_table(
                ptgd_strategy_highlight_rows(ptgd_strategy),
                ["dataset", "model", "ngi_f1_macro", "random_mean_f1_macro", "f1_delta", "random_trials"],
                {
                    "ngi_f1_macro": "NGI F1",
                    "random_mean_f1_macro": "Random Mean F1",
                    "f1_delta": "NGI - Random",
                },
                max_rows=20,
            ),
            "",
        ])

    if kd:
        lines.extend([
            "### Lite KD Loss",
            "",
            "KD behavior is dataset-dependent. CSTNET-TLS1.3 benefits from logits KD, while CipherSpectrum currently prefers CE-only or very light regularization. Embedding KD does not reduce parameters/FLOPs and should be treated as an optional ablation component rather than a core compression source.",
            "",
            markdown_table(
                kd_highlight_rows(kd),
                ["dataset", "case_name", "kd_alpha", "lambda_emb", "accuracy", "f1_macro", "loss"],
                {
                    "case_name": "Loss Setting",
                },
                max_rows=20,
            ),
            "",
        ])

    if lambda_refine:
        lines.extend([
            "### Embedding KD Lambda Refinement",
            "",
            "The lambda refinement sweep confirms that embedding KD has little positive effect in the current main setting. Very small lambdas mostly preserve the CE/logits result, while larger lambda can hurt.",
            "",
            markdown_table(
                lambda_refine,
                ["dataset", "case_name", "lambda_emb", "accuracy", "f1_macro", "loss"],
                {
                    "case_name": "Lambda Case",
                },
                max_rows=30,
            ),
            "",
        ])

    if width:
        lines.extend([
            "### Lite Width Pareto",
            "",
            "Width compression controls the Lite backbone hidden dimension. `d_lite=20` is the current balanced setting; smaller widths improve efficiency, while larger widths help on harder datasets but increase effective FLOPs.",
            "",
            markdown_table(
                width_highlight_rows(width),
                ["dataset", "case_name", "d_lite", "accuracy", "f1_macro", "params_total", "effective_sparse_flops_per_batch", "f1_per_effective_gflop"],
                {
                    "case_name": "Width Case",
                    "params_total": "Params (M)",
                    "effective_sparse_flops_per_batch": "Effective GFLOPs/batch",
                },
                max_rows=20,
            ),
            "",
        ])

    if key:
        lines.extend([
            "## Ablation Inventory",
            "",
            markdown_table(ablation_inventory(key), ["dataset", "group", "rows"], max_rows=100),
            "",
            "Recommended paper-facing views are exported as separate CSV files:",
            "",
        ])
        for name in ["key_ablation", "projection_init", "ptgd_strategy", "topk_sweep", "random_topk_sweep", "kd_ablation", "width_pareto", "lambda_refine"]:
            if name in written:
                lines.append(f"- `{relative_or_absolute(written[name], output_dir.parent)}`")
        lines.append("")

    lines.extend([
        "## Output Tables",
        "",
    ])
    for name, path in sorted(written.items()):
        lines.append(f"- `{name}`: `{relative_or_absolute(path, output_dir.parent)}`")
    lines.extend([
        "",
        "## Notes",
        "",
        "- The main table uses the E2E default `comparison_summary.csv` from each dataset.",
        "- Effective sparse FLOPs are used when available; otherwise they are filled from CPU benchmark summaries when model names match.",
        "- For ablations, CSTNET-TLS1.3 uses the standardized ablation table when present; CipherSpectrum uses the available ablation summary.",
        "- Embedding KD should be interpreted as an optional ablation component, not the main compression source.",
    ])

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "results_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize PTT experiment results across datasets.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    dataset_paths = [DatasetPaths(dataset=d, root=results_root / d) for d in args.datasets]
    tables = combine_existing(dataset_paths)
    written = write_tables(tables, output_dir)
    md_path = generate_markdown(tables, written, output_dir, results_root)
    print(f"[done] wrote {md_path}")
    print(f"[done] wrote {len(written)} table(s) under {output_dir / 'tables'}")


if __name__ == "__main__":
    main()
