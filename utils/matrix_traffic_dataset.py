from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from utils.data_loader_ptga_le import GNNTrafficDataset
from utils.model_ready_cache import field_encoding_fingerprints, load_ready_manifest
from utils.pyg_batch_utils import select_fixed_size_graphs


class MatrixTrafficDataset(GNNTrafficDataset):
    """PTT-compatible Dataset backed by a compact K-specific NPZ matrix store."""

    def __init__(
        self,
        *,
        ready_dir: Path | str,
        split: str,
        view_field_names: Sequence[str],
        expected_packets_per_flow: int,
        config_path: str,
        vocab_path: str,
        enabled_layers: Optional[List[str]],
        use_flow_features: bool = False,
        use_ip_address: bool = True,
        use_mac_address: bool = True,
        use_port: bool = True,
        backbone_mode: str = "expert_local",
        enable_virtual_sink: bool = False,
        virtual_sink_name: str = "__VIRTUAL_SINK__",
        distilled_graph_spec_path: Optional[str] = None,
        static_batch_cache_size: int = 4,
        share_memory: bool = True,
        compact_grouped_dispatch: bool = False,
        compact_always_keep_experts: Sequence[str] = ("ip", "tcp_core"),
        counter_mode: str = "legacy_raw",
        numerical_mode: str = "legacy_bn",
        ptg_root_mode: str = "legacy_global_root",
        sink_in_readout: bool = True,
        enforce_physical_only_batch: bool = False,
    ) -> None:
        if use_flow_features:
            raise ValueError("model-ready matrix cache v1 does not contain flow features")
        self.ready_dir = Path(ready_dir)
        self.compact_grouped_dispatch = bool(compact_grouped_dispatch)
        self.compact_always_keep_experts = {
            str(name) for name in compact_always_keep_experts
        }
        self.ready_manifest = load_ready_manifest(
            self.ready_dir,
            expected_packets_per_flow=expected_packets_per_flow,
        )
        manifest_counter_mode = str(self.ready_manifest.get("counter_mode", "legacy_raw"))
        manifest_numerical_mode = str(self.ready_manifest.get("numerical_mode", "legacy_bn"))
        req_counter_mode = str(counter_mode).strip().lower()
        req_numerical_mode = str(numerical_mode).strip().lower()
        if manifest_counter_mode != req_counter_mode:
            raise ValueError(
                f"model-ready cache counter_mode mismatch: cache={manifest_counter_mode!r}, requested={req_counter_mode!r}"
            )
        if manifest_numerical_mode != req_numerical_mode:
            raise ValueError(
                f"model-ready cache numerical_mode mismatch: cache={manifest_numerical_mode!r}, requested={req_numerical_mode!r}"
            )
        requested_encoding = field_encoding_fingerprints(
            config_path=Path(config_path),
            vocab_path=Path(vocab_path),
            field_names=view_field_names,
            use_port=use_port,
            counter_mode=req_counter_mode,
            numerical_mode=req_numerical_mode,
        )
        cached_encoding = self.ready_manifest.get("field_encoding_fingerprints", {})
        incompatible = sorted(
            field
            for field, fingerprint in requested_encoding.items()
            if cached_encoding.get(field) != fingerprint
        )
        if incompatible:
            raise ValueError(
                "model-ready cache encoding contract mismatch for fields: "
                f"{incompatible}"
            )
        if split not in self.ready_manifest["splits"]:
            raise ValueError(f"split is absent from ready cache: {split!r}")
        self.ready_split = str(split)
        requested_fields = [str(field) for field in view_field_names]
        available_fields = set(self.ready_manifest["field_names"])
        missing = [field for field in requested_fields if field not in available_fields]
        if missing:
            raise ValueError(f"view fields are absent from ready cache: {missing}")

        schema = pd.DataFrame(
            {
                "label_id": pd.Series(dtype=np.int64),
                "stream_id": pd.Series(dtype=str),
                **{field: pd.Series(dtype=str) for field in requested_fields},
            }
        )
        super().__init__(
            schema,
            config_path=config_path,
            vocab_path=vocab_path,
            enabled_layers=enabled_layers,
            use_flow_features=False,
            use_ip_address=use_ip_address,
            use_mac_address=use_mac_address,
            use_port=use_port,
            backbone_mode=backbone_mode,
            enable_virtual_sink=enable_virtual_sink,
            virtual_sink_name=virtual_sink_name,
            obfuscation_config=None,
            distilled_graph_spec_path=distilled_graph_spec_path,
            static_batch_cache_size=static_batch_cache_size,
            counter_mode=req_counter_mode,
            numerical_mode=req_numerical_mode,
            numerical_stats=self.ready_manifest.get("numerical_stats") or {},
            fit_packets_per_flow=int(expected_packets_per_flow),
            ptg_root_mode=ptg_root_mode,
            sink_in_readout=sink_in_readout,
            enforce_physical_only_batch=enforce_physical_only_batch,
        )

        with np.load(self.ready_dir / f"{split}.npz", allow_pickle=False) as arrays:
            self.categorical_matrix = torch.from_numpy(
                np.array(arrays["categorical_values"], dtype=np.int32, copy=True)
            )
            self.numerical_matrix = torch.from_numpy(
                np.array(arrays["numerical_values"], dtype=np.float32, copy=True)
            )
            self.labels = torch.from_numpy(
                np.array(arrays["labels"], dtype=np.int64, copy=True)
            )
            self.flow_ids = torch.from_numpy(
                np.array(arrays["flow_ids"], dtype=np.int64, copy=True)
            )
            self.source_row_indices = torch.from_numpy(
                np.array(arrays["source_row_indices"], dtype=np.int64, copy=True)
            )
            self.packet_positions = torch.from_numpy(
                np.array(arrays["packet_positions"], dtype=np.int64, copy=True)
            )
            cached_field_presence_bits = np.array(
                arrays["field_presence_bits"], dtype=np.uint8, copy=True
            )
            if "packet_dir" in arrays.files:
                self.packet_direction = torch.from_numpy(
                    np.array(arrays["packet_dir"], dtype=np.int8, copy=True)
                )
            else:
                self.packet_direction = torch.ones(len(self.labels), dtype=torch.int8)
            if "informative_mask" in arrays.files:
                self.informative_packet_mask = torch.from_numpy(
                    np.array(arrays["informative_mask"], dtype=np.uint8, copy=True) > 0
                )
            else:
                self.informative_packet_mask = torch.ones(len(self.labels), dtype=torch.bool)

        categorical_fields = list(self.ready_manifest["categorical_fields"])
        numerical_fields = list(self.ready_manifest["numerical_fields"])
        self.categorical_column = {
            field: index for index, field in enumerate(categorical_fields)
        }
        self.numerical_column = {
            field: index for index, field in enumerate(numerical_fields)
        }
        # Presence must follow the active view/graph, not the cache's superset
        # field scope. Otherwise a D2-only field could spuriously activate a D0
        # expert for the same packet.
        cached_field_presence = np.unpackbits(
            cached_field_presence_bits,
            axis=1,
            count=len(self.ready_manifest["field_names"]),
            bitorder="little",
        )
        cached_field_column = {
            field: index
            for index, field in enumerate(self.ready_manifest["field_names"])
        }
        if numerical_fields:
            num_pres_cols = [cached_field_presence[:, cached_field_column[f]] for f in numerical_fields]
            self.numerical_presence_matrix = torch.from_numpy(
                np.ascontiguousarray(np.column_stack(num_pres_cols), dtype=np.uint8)
            )
        else:
            self.numerical_presence_matrix = torch.empty((len(self.labels), 0), dtype=torch.uint8)
        expert_presence_columns = []
        for expert in self.expert_names:
            real_nodes = list(self.expert_graphs[expert].get("real_nodes", []))
            columns = [cached_field_column[field] for field in real_nodes]
            if columns:
                present = cached_field_presence[:, columns].any(axis=1)
            else:
                present = np.zeros(len(self.labels), dtype=bool)
            expert_presence_columns.append(present.astype(np.float32, copy=False))
        if expert_presence_columns:
            expert_presence = np.column_stack(expert_presence_columns)
        else:
            expert_presence = np.empty((len(self.labels), 0), dtype=np.float32)
        self.expert_presence_cache = torch.from_numpy(
            np.ascontiguousarray(expert_presence, dtype=np.float32)
        )

        if share_memory:
            for tensor in (
                self.categorical_matrix,
                self.numerical_matrix,
                self.numerical_presence_matrix,
                self.labels,
                self.flow_ids,
                self.source_row_indices,
                self.packet_positions,
                self.packet_direction,
                self.informative_packet_mask,
                self.expert_presence_cache,
            ):
                tensor.share_memory_()

        # The matrix backend owns its grouped matrices; discard the empty
        # per-field tensors initialized only to reuse graph construction.
        self.tensor_cache = {}

    def collate_from_index(self, batch_indices: List[int]) -> Dict[str, Any]:
        if len(batch_indices) == 0:
            return {}
        idx = torch.as_tensor(batch_indices, dtype=torch.long)
        batch_size = int(idx.numel())
        labels = self.labels.index_select(0, idx)
        flow_ids = self.flow_ids.index_select(0, idx)
        packet_positions = self.packet_positions.index_select(0, idx)
        packet_dir = self.packet_direction.index_select(0, idx)
        informative_mask = self.informative_packet_mask.index_select(0, idx)
        categorical_batch = self.categorical_matrix.index_select(0, idx)
        numerical_batch = self.numerical_matrix.index_select(0, idx)
        numerical_pres_batch = (
            self.numerical_presence_matrix.index_select(0, idx)
            if self.numerical_mode == "presence_norm_v2"
            else None
        )
        batched: Dict[str, Any] = {}

        for expert_name, graph_info in self.expert_graphs.items():
            real_nodes = set(graph_info["real_nodes"])
            feature_dict: Dict[str, torch.Tensor] = {}
            iter_nodes = (
                graph_info["real_nodes"]
                if self.enforce_physical_only_batch
                else graph_info["all_nodes"]
            )
            for field_name in iter_nodes:
                if field_name in real_nodes and field_name in self.categorical_column:
                    feature_dict[field_name] = categorical_batch[
                        :, self.categorical_column[field_name]
                    ].to(dtype=torch.long)
                elif field_name in real_nodes and field_name in self.numerical_column:
                    col_idx = self.numerical_column[field_name]
                    if self.numerical_mode == "presence_norm_v2" and numerical_pres_batch is not None:
                        feature_dict[field_name] = torch.stack(
                            [
                                numerical_batch[:, col_idx],
                                numerical_pres_batch[:, col_idx].to(dtype=torch.float32),
                            ],
                            dim=-1,
                        )
                    else:
                        feature_dict[field_name] = numerical_batch[:, col_idx]
                elif not self.enforce_physical_only_batch:
                    config_type = self.config.get(field_name, {}).get("type", "categorical")
                    if config_type == "numerical" and self.numerical_mode == "presence_norm_v2":
                        feature_dict[field_name] = torch.zeros((batch_size, 2), dtype=torch.float32)
                    else:
                        dtype = torch.float32 if config_type == "numerical" else torch.long
                        feature_dict[field_name] = torch.zeros(batch_size, dtype=dtype)

            num_nodes_per_graph = len(graph_info["all_nodes"])
            edge_index, batch_vec = self._get_batch_structure(
                expert_name,
                graph_info,
                batch_size,
            )
            batched[expert_name] = Data(
                edge_index=edge_index,
                batch=batch_vec,
                y=labels,
                num_nodes=batch_size * num_nodes_per_graph,
                **feature_dict,
            )

        presence_batch = self.expert_presence_cache.index_select(0, idx)
        if self.compact_grouped_dispatch:
            for expert_index, expert_name in enumerate(self.expert_names):
                if expert_name in self.compact_always_keep_experts:
                    continue
                active_indices = torch.nonzero(
                    presence_batch[:, expert_index] > 0.0,
                    as_tuple=False,
                ).view(-1)
                compact_data = select_fixed_size_graphs(
                    batched[expert_name],
                    graph_indices=active_indices,
                    num_nodes_per_graph=len(self.expert_graphs[expert_name]["all_nodes"]),
                )
                compact_data.original_graph_indices = active_indices
                compact_data.original_graph_count = batch_size
                batched[expert_name] = compact_data

        batched["flow_ids"] = flow_ids
        batched["packet_positions"] = packet_positions
        batched["packet_dir"] = packet_dir
        batched["informative_mask"] = informative_mask
        batched["expert_presence_mask"] = presence_batch
        batched["expert_presence_names"] = list(self.expert_names)
        return batched
