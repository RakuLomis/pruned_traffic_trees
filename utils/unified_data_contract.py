from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

import ssl_distill_comparison as ssl
from utils.data_loader_ptga_le import GNNTrafficDataset
from utils.flow_batch_components import FlowCentricBatchSampler
from utils.matrix_traffic_dataset import MatrixTrafficDataset
from utils.model_ready_cache import load_ready_manifest, resolve_ready_store


def resolve_effective_vocab_path(cfg: Any) -> Path:
    override = getattr(cfg, "vocab_path_override", None)
    if override:
        return Path(str(override))
    return Path(cfg.root_path) / "categorical_vocabs" / f"{cfg.dataset_name}_vocabs.yaml"


def resolve_effective_audit_path(cfg: Any) -> Path:
    override = getattr(cfg, "data_quality_audit_path", None)
    if override:
        return Path(str(override))
    return Path(cfg.root_path) / "reports" / f"{cfg.dataset_name}_data_quality_audit.json"


def resolve_physical_flows_per_batch(cfg: Any) -> int:
    if bool(getattr(cfg, "enable_dynamic_flow_working_set", False)):
        working_set = ssl.resolve_dynamic_flow_working_set(
            int(cfg.flow_micro_packets_per_flow),
            int(getattr(cfg, "target_packets_per_device_batch", 1024)),
            int(getattr(cfg, "target_effective_flows_per_update", cfg.flow_macro_flows_per_batch)),
            int(getattr(cfg, "min_physical_flows_per_batch", 2)),
        )
        return int(working_set["physical_flows_per_batch"])
    return int(cfg.flow_macro_flows_per_batch)


def resolve_available_schema_fields(cfg: Any) -> Tuple[List[str], List[str]]:
    """Resolve effective schema fields for PTG-D compilation across NPZ and CSV backends."""
    drop_fields = [str(x).strip() for x in (getattr(cfg, "drop_field_names", ()) or ()) if str(x).strip()]
    drop_set = set(drop_fields)
    include_fields = getattr(cfg, "include_field_names", None)

    split_dir = Path(cfg.root_path) / "datasets_split" / str(cfg.dataset_name)
    train_csv = split_dir / "train_set.csv"

    if include_fields is not None:
        candidate = [str(f) for f in include_fields]
        if train_csv.is_file():
            csv_cols = set(pd.read_csv(train_csv, dtype=str, nrows=0).columns.tolist())
            candidate = [f for f in candidate if f in csv_cols]
        dropped = [f for f in candidate if f in drop_set]
        effective = [f for f in candidate if f not in drop_set]
        return effective, dropped

    if train_csv.is_file():
        cols = [str(c) for c in pd.read_csv(train_csv, dtype=str, nrows=0).columns.tolist()]
        protected = {"label", "label_id", "flow_id", "stream_id"}
        dropped = [c for c in cols if c in drop_set and c not in protected]
        effective = [c for c in cols if c not in drop_set]
        return effective, dropped

    ready_path = getattr(cfg, "model_ready_cache_path", None)
    if ready_path:
        manifest = load_ready_manifest(
            Path(ready_path),
            expected_packets_per_flow=int(cfg.flow_micro_packets_per_flow),
            verify_artifacts=False,
        )
        cols = [str(c) for c in manifest.get("field_names", [])]
        dropped = [c for c in cols if c in drop_set]
        effective = [c for c in cols if c not in drop_set]
        return effective, dropped

    raise FileNotFoundError(
        f"Cannot resolve dataset fields: neither include_field_names, {train_csv}, "
        "nor model_ready_cache_path is available."
    )


def build_unified_dataloaders(
    cfg: Any,
    distilled_spec_path: Optional[str] = None,
    *,
    eval_only: bool = False,
) -> Tuple[GNNTrafficDataset, Optional[DataLoader], Optional[DataLoader], DataLoader, int]:
    """Unified Full / Distilled / Lite data loader supporting NPZ ready-cache and CSV backends."""
    split_dir = Path(cfg.root_path) / "datasets_split" / str(cfg.dataset_name)
    train_csv_path = split_dir / "train_set.csv"
    val_csv_path = split_dir / "validation_set.csv"
    test_csv_path = split_dir / "test_set.csv"

    vocab_path = resolve_effective_vocab_path(cfg)
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    audit_path = resolve_effective_audit_path(cfg)
    require_audit = bool(getattr(cfg, "require_data_quality_audit", False))
    ssl.load_data_quality_preflight(audit_path, required=require_audit)

    include_fields = getattr(cfg, "include_field_names", None)
    include_labels = getattr(cfg, "include_label_names", None)
    drop_fields = tuple(str(x).strip() for x in (getattr(cfg, "drop_field_names", ()) or ()) if str(x).strip())
    drop_set = set(drop_fields)

    requested_backend = str(getattr(cfg, "dataset_backend", "csv")).strip().lower()
    if requested_backend not in {"csv", "npz", "auto"}:
        raise ValueError(f"Unsupported dataset_backend: {requested_backend!r}")
    cache_policy = str(getattr(cfg, "model_ready_cache_policy", "require")).strip().lower()
    if cache_policy not in {"require", "build_if_missing"}:
        raise ValueError(f"Unsupported model_ready_cache_policy: {cache_policy!r}")
    selection_policy = str(getattr(cfg, "packet_selection_policy", "first_n"))
    counter_mode = str(getattr(cfg, "counter_mode", "legacy_raw")).strip().lower()
    numerical_mode = str(getattr(cfg, "numerical_mode", "legacy_bn")).strip().lower()
    ptg_root_mode = str(getattr(cfg, "ptg_root_mode", "legacy_global_root")).strip().lower()
    sink_in_readout = bool(getattr(cfg, "sink_in_readout", True))
    enforce_phys_batch = bool(getattr(cfg, "enforce_physical_only_batch", False))

    ready_cache_path = getattr(cfg, "model_ready_cache_path", None)
    ready_cache_root = getattr(cfg, "model_ready_cache_root", None)
    ready_dir = Path(ready_cache_path) if ready_cache_path else None
    dataset_backend = requested_backend

    if requested_backend in {"npz", "auto"} and ready_dir is None:
        if include_fields is None or include_labels is None:
            if requested_backend == "npz":
                raise ValueError(
                    "NPZ backend requires explicit include_field_names and include_label_names "
                    "(load a D2 view manifest or pass --u1-config)."
                )
            dataset_backend = "csv"
        elif ready_cache_root:
            effective_fields = [str(f) for f in include_fields if str(f) not in drop_set]
            try:
                ready_dir = resolve_ready_store(
                    cache_root=Path(ready_cache_root),
                    dataset_name=str(cfg.dataset_name),
                    packets_per_flow=int(cfg.flow_micro_packets_per_flow),
                    selection_policy=selection_policy,
                    field_names=effective_fields,
                    label_names=[str(x) for x in include_labels],
                    config_path=Path(cfg.config_path),
                    vocab_path=vocab_path,
                    use_port=bool(cfg.use_port),
                    cache_policy=cache_policy,
                    split_paths={
                        "train": train_csv_path,
                        "validation": val_csv_path,
                        "test": test_csv_path,
                    },
                    counter_mode=counter_mode,
                    numerical_mode=numerical_mode,
                )
                dataset_backend = "npz"
            except FileNotFoundError:
                if requested_backend == "npz":
                    raise
                dataset_backend = "csv"
        elif requested_backend == "npz":
            raise ValueError("NPZ backend requires model_ready_cache_path or model_ready_cache_root")
        else:
            dataset_backend = "csv"
    elif requested_backend == "auto":
        dataset_backend = "npz"

    raw_num_workers = (
        getattr(cfg, "model_ready_num_workers", None)
        if dataset_backend == "npz" and getattr(cfg, "model_ready_num_workers", None) is not None
        else getattr(cfg, "num_workers", 0)
    )
    effective_num_workers = int(raw_num_workers or 0)
    if effective_num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    sink_name = str(getattr(cfg, "sink_name", getattr(cfg, "virtual_sink_name", "__VIRTUAL_SINK__")))
    enable_virtual_sink = bool(getattr(cfg, "keep_sink", getattr(cfg, "enable_virtual_sink", True)))

    common_ds_kwargs: Dict[str, Any] = {
        "config_path": str(cfg.config_path),
        "vocab_path": str(vocab_path),
        "enabled_layers": list(cfg.enabled_layers),
        "use_flow_features": False,
        "use_ip_address": bool(cfg.use_ip_address),
        "use_mac_address": bool(cfg.use_mac_address),
        "use_port": bool(cfg.use_port),
        "backbone_mode": "expert_local",
        "enable_virtual_sink": enable_virtual_sink,
        "virtual_sink_name": sink_name,
        "distilled_graph_spec_path": distilled_spec_path,
        "counter_mode": counter_mode,
        "numerical_mode": numerical_mode,
        "ptg_root_mode": ptg_root_mode,
        "sink_in_readout": sink_in_readout,
        "enforce_physical_only_batch": enforce_phys_batch,
    }

    if dataset_backend == "npz":
        if ready_dir is None:
            raise ValueError("model-ready NPZ cache directory could not be resolved")
        ready_manifest = load_ready_manifest(
            ready_dir,
            expected_packets_per_flow=int(cfg.flow_micro_packets_per_flow),
        )
        if str(ready_manifest.get("packet_selection_policy")) != selection_policy:
            raise ValueError("model-ready cache packet selection policy mismatch")
        if str(ready_manifest.get("dataset_name")) != str(cfg.dataset_name):
            raise ValueError("model-ready cache dataset_name mismatch")

        if include_fields is not None:
            effective_field_names = [str(f) for f in include_fields if str(f) not in drop_set]
        else:
            effective_field_names = [
                str(f) for f in ready_manifest["field_names"] if str(f) not in drop_set
            ]
        missing_ready_fields = sorted(set(effective_field_names) - set(ready_manifest["field_names"]))
        if missing_ready_fields:
            raise ValueError(f"model-ready cache is missing run fields: {missing_ready_fields}")

        if include_labels is not None:
            requested_labels = sorted(str(label) for label in include_labels)
            cached_labels = sorted(str(label) for label in ready_manifest["label_to_id"])
            if requested_labels != cached_labels:
                raise ValueError("model-ready cache label scope does not match run config")

        label_to_id = {str(k): int(v) for k, v in ready_manifest["label_to_id"].items()}
        num_classes = int(max(2, len(label_to_id)))
        has_val = (not eval_only) and int(
            ready_manifest["splits"].get("validation", {}).get("effective_rows", 0)
        ) > 0

        static_cache_size = int(getattr(cfg, "model_ready_static_batch_cache_size", 4))
        share_mem = bool(getattr(cfg, "model_ready_share_memory", True)) and effective_num_workers > 0
        compact_dispatch = bool(getattr(cfg, "compact_grouped_dispatch", False))
        always_keep = tuple(getattr(cfg, "sparse_always_keep_experts", ("ip", "tcp_core")))

        def _make_npz_ds(split_name: str) -> MatrixTrafficDataset:
            return MatrixTrafficDataset(
                ready_dir=ready_dir,
                split=split_name,
                view_field_names=effective_field_names,
                expected_packets_per_flow=int(cfg.flow_micro_packets_per_flow),
                static_batch_cache_size=static_cache_size,
                share_memory=share_mem,
                compact_grouped_dispatch=compact_dispatch,
                compact_always_keep_experts=always_keep,
                **common_ds_kwargs,
            )

        test_ds = _make_npz_ds("test")
        train_ds = test_ds if eval_only else _make_npz_ds("train")
        val_ds = _make_npz_ds("validation") if has_val else None
    else:
        if eval_only and include_labels is not None:
            test_df_raw = pd.read_csv(test_csv_path, dtype=str)
            test_df_raw = ssl.apply_experiment_view(
                test_df_raw,
                include_field_names=include_fields,
                include_label_names=include_labels,
            )
            test_df_eff, _ = ssl.drop_configured_fields_from_dataframe(test_df_raw, drop_fields)
            label_to_id = {name: idx for idx, name in enumerate(sorted(str(x) for x in include_labels))}
            test_df = ssl.ensure_label_columns(test_df_eff, label_to_id)
            test_ds = GNNTrafficDataset(test_df, obfuscation_config=None, **common_ds_kwargs)
            train_ds = test_ds
            val_ds = None
            num_classes = int(max(2, len(label_to_id)))
        else:
            train_df_raw = pd.read_csv(train_csv_path, dtype=str)
            val_df_raw = pd.read_csv(val_csv_path, dtype=str) if (not eval_only and val_csv_path.exists()) else pd.DataFrame()
            test_df_raw = pd.read_csv(test_csv_path, dtype=str)

            train_df_raw = ssl.apply_experiment_view(
                train_df_raw,
                include_field_names=include_fields,
                include_label_names=include_labels,
            )
            if len(val_df_raw):
                val_df_raw = ssl.apply_experiment_view(
                    val_df_raw,
                    include_field_names=include_fields,
                    include_label_names=include_labels,
                )
            test_df_raw = ssl.apply_experiment_view(
                test_df_raw,
                include_field_names=include_fields,
                include_label_names=include_labels,
            )

            train_df_eff, train_dropped = ssl.drop_configured_fields_from_dataframe(train_df_raw, drop_fields)
            val_df_eff, val_dropped = ssl.drop_configured_fields_from_dataframe(val_df_raw, drop_fields)
            test_df_eff, test_dropped = ssl.drop_configured_fields_from_dataframe(test_df_raw, drop_fields)
            dropped_meta = {"train": train_dropped, "validation": val_dropped, "test": test_dropped}
            if any(dropped_meta.values()):
                print(f"[schema-drop] removed configured fields before data build: {dropped_meta}")

            if include_labels is not None:
                label_to_id = {name: idx for idx, name in enumerate(sorted(str(x) for x in include_labels))}
            else:
                label_to_id = ssl.build_label_mapping(train_df_eff, val_df_eff, test_df_eff)

            train_df = ssl.ensure_label_columns(train_df_eff, label_to_id)
            val_df = ssl.ensure_label_columns(val_df_eff, label_to_id) if len(val_df_eff) else pd.DataFrame()
            test_df = ssl.ensure_label_columns(test_df_eff, label_to_id)
            num_classes = int(max(2, len(label_to_id)))

            fit_k = int(cfg.flow_micro_packets_per_flow)
            if eval_only:
                if numerical_mode == "presence_norm_v2" and train_csv_path.is_file():
                    tr_raw = pd.read_csv(train_csv_path, dtype=str)
                    tr_raw = ssl.apply_experiment_view(tr_raw, include_field_names=include_fields, include_label_names=include_labels)
                    tr_eff, _ = ssl.drop_configured_fields_from_dataframe(tr_raw, drop_fields)
                    tr_df_tmp = ssl.ensure_label_columns(tr_eff, label_to_id)
                    tr_tmp_ds = GNNTrafficDataset(tr_df_tmp, obfuscation_config=None, fit_packets_per_flow=fit_k, **common_ds_kwargs)
                    fitted_stats = dict(tr_tmp_ds.numerical_stats)
                    del tr_tmp_ds
                else:
                    fitted_stats = None
                test_ds = GNNTrafficDataset(test_df, obfuscation_config=None, numerical_stats=fitted_stats, fit_packets_per_flow=fit_k, **common_ds_kwargs)
                train_ds = test_ds
                val_ds = None
            else:
                train_ds = GNNTrafficDataset(train_df, obfuscation_config=None, fit_packets_per_flow=fit_k, **common_ds_kwargs)
                fitted_stats = dict(train_ds.numerical_stats) if numerical_mode == "presence_norm_v2" else None
                test_ds = GNNTrafficDataset(test_df, obfuscation_config=None, numerical_stats=fitted_stats, fit_packets_per_flow=fit_k, **common_ds_kwargs)
                val_ds = GNNTrafficDataset(val_df, obfuscation_config=None, numerical_stats=fitted_stats, fit_packets_per_flow=fit_k, **common_ds_kwargs) if len(val_df) else None

    seed = int(getattr(cfg, "seed", 42))
    gen = torch.Generator()
    gen.manual_seed(seed)
    persistent = bool(getattr(cfg, "persistent_workers", False)) and effective_num_workers > 0
    common_loader_kwargs: Dict[str, Any] = {
        "num_workers": effective_num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": ssl.seed_worker,
        "persistent_workers": persistent,
        "generator": gen,
    }
    if effective_num_workers > 0:
        common_loader_kwargs["prefetch_factor"] = int(getattr(cfg, "prefetch_factor", 2))

    packets_per_flow = int(cfg.flow_micro_packets_per_flow)
    physical_flows_per_batch = resolve_physical_flows_per_batch(cfg)
    flow_centric = bool(getattr(cfg, "enable_flow_centric_batching", True))
    drop_last_train = bool(getattr(cfg, "drop_last_train_flow_batch", False))

    def _make_loader(ds: Optional[GNNTrafficDataset], *, is_train: bool) -> Optional[DataLoader]:
        if ds is None:
            return None
        if flow_centric:
            sampler = FlowCentricBatchSampler(
                ds.flow_ids,
                packets_per_flow=packets_per_flow,
                flows_per_batch=physical_flows_per_batch,
                shuffle_flows=is_train,
                drop_last=(drop_last_train if is_train else False),
                seed=seed,
            )
            return DataLoader(
                ds,
                batch_sampler=sampler,
                collate_fn=ds.collate_from_index,
                **common_loader_kwargs,
            )
        return DataLoader(
            ds,
            batch_size=int(getattr(cfg, "batch_size", 1024)),
            shuffle=is_train,
            drop_last=is_train,
            collate_fn=ds.collate_from_index,
            **common_loader_kwargs,
        )

    train_loader = None if eval_only else _make_loader(train_ds, is_train=True)
    val_loader = None if eval_only else _make_loader(val_ds, is_train=False)
    test_loader = _make_loader(test_ds, is_train=False)
    if test_loader is None:
        raise RuntimeError("Failed to construct test DataLoader")
    return train_ds, train_loader, val_loader, test_loader, num_classes
