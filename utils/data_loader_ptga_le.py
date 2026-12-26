import torch
from torch.utils.data import Dataset
import pandas as pd
import yaml
import os
from tqdm import tqdm
import numpy as np
from torch_geometric.data import Data 
from models.FieldEmbedding import FieldEmbedding
from utils.dataframe_tools import protocol_tree, add_root_layer
from collections import OrderedDict, defaultdict
import hashlib
import json
import torch.nn as nn
from typing import Dict, List, Any, Mapping
from typing import Optional
import gc

from utils.field_matrix_encoder import (
    canonicalize_categorical_series,
    encode_field_series,
)
from utils.flow_counter_normalizer import (
    RELATIVE_COUNTER_FIELDS,
    VALID_COUNTER_MODES,
    VALID_NUMERICAL_MODES,
    compute_packet_relative_numerical_columns,
    fit_observed_log1p_stats,
    is_present_series,
    standardize_observed_log1p,
)


VALID_PTG_ROOT_MODES = ("legacy_global_root", "expert_subtree_root_v2")


def compile_expert_ptg_hierarchy(
    real_nodes: List[str],
    *,
    backbone_mode: str = "expert_local",
    ptg_root_mode: str = "legacy_global_root",
) -> Dict[str, List[str]]:
    """Build expert PTG hierarchy and optionally contract unary above-expert root chains."""
    ptg_root_mode = str(ptg_root_mode).strip().lower()
    if ptg_root_mode not in VALID_PTG_ROOT_MODES:
        raise ValueError(f"Unsupported ptg_root_mode: {ptg_root_mode!r}")

    if backbone_mode == "expert_local":
        ptree = protocol_tree(real_nodes, list_layers=None, logical_tree=True)
    else:
        ptree = protocol_tree(real_nodes, list_layers=["eth", "ip", "tcp", "tls"], logical_tree=True)
    ptree.pop("statistics", None)

    if ptg_root_mode == "legacy_global_root":
        add_root_layer(ptree, mode="protocol_only")
        ptree.pop("statistics", None)
        return ptree

    physical_set = set(real_nodes)
    cleaned: Dict[str, List[str]] = {
        str(parent): [str(c) for c in children if str(c) != "statistics"]
        for parent, children in ptree.items()
        if str(parent) not in {"statistics", "root"}
    }
    while True:
        parents = set(cleaned.keys())
        all_children = {c for ch in cleaned.values() for c in ch}
        roots = sorted(parents - all_children)
        if len(roots) != 1:
            break
        top = roots[0]
        top_children = cleaned.get(top, [])
        if top in physical_set or len(top_children) != 1:
            break
        only_child = top_children[0]
        cleaned.pop(top, None)
        if only_child not in cleaned and only_child not in physical_set:
            cleaned[only_child] = []
    return cleaned


def build_node_roles_and_readout(
    all_nodes: List[str],
    real_nodes: List[str],
    *,
    virtual_sink_name: str = "__VIRTUAL_SINK__",
    sink_in_readout: bool = True,
) -> tuple[Dict[str, str], List[int]]:
    physical_set = set(real_nodes)
    node_roles = {
        str(n): (
            "sink"
            if str(n) == str(virtual_sink_name)
            else "root"
            if str(n) == "root"
            else "physical"
            if str(n) in physical_set
            else "abstract"
        )
        for n in all_nodes
    }
    if sink_in_readout:
        readout_indices = list(range(len(all_nodes)))
    else:
        readout_indices = [
            idx for idx, n in enumerate(all_nodes) if str(n) != str(virtual_sink_name)
        ]
        if not readout_indices:
            readout_indices = list(range(len(all_nodes)))
    return node_roles, readout_indices


class GNNTrafficDataset(Dataset):
    """
    NNtaset?
    _getitem__taFrameyG?Data)?
    """
    def __init__(self, dataframe: pd.DataFrame, config_path: str, vocab_path: str, 
                #  enabled_layers: List[str] | None, 
                enabled_layers: Optional[List[str]], 
                node_feature_dim: int=128, 
                use_flow_features: bool = False, use_ip_address: bool = True, use_mac_address: bool = True, 
                use_port: bool = True, 
                backbone_mode: str = 'expert_local',
                 enable_virtual_sink: bool = False,
                 virtual_sink_name: str = "__VIRTUAL_SINK__",
                 obfuscation_config: Optional[Dict[str, Any]] = None,
                 distilled_graph_spec_path: Optional[str] = None,
                 static_batch_cache_size: int = 0,
                 counter_mode: str = "legacy_raw",
                 numerical_mode: str = "legacy_bn",
                 numerical_stats: Optional[Mapping[str, Mapping[str, float]]] = None,
                 fit_packets_per_flow: int = 32,
                 ptg_root_mode: str = "legacy_global_root",
                 sink_in_readout: bool = True,
                 enforce_physical_only_batch: bool = False):
        super().__init__()
        print(f"\nInitializing Hierarchical GNNTrafficDataset (Flow Features: {use_flow_features})...")
        self.use_flow_features = use_flow_features
        self.use_ip_address = use_ip_address 
        self.use_mac_address = use_mac_address 
        self.use_port = use_port 
        self.backbone_mode = backbone_mode
        self.enable_virtual_sink = bool(enable_virtual_sink)
        self.virtual_sink_name = str(virtual_sink_name)
        self.obfuscation_config = obfuscation_config
        self.distilled_graph_spec_path = distilled_graph_spec_path
        self.static_batch_cache_size = max(0, int(static_batch_cache_size))
        self._batch_structure_cache: OrderedDict = OrderedDict()
        self.counter_mode = str(counter_mode).strip().lower()
        if self.counter_mode not in VALID_COUNTER_MODES:
            raise ValueError(f"Unsupported counter_mode: {self.counter_mode!r}")
        self.numerical_mode = str(numerical_mode).strip().lower()
        if self.numerical_mode not in VALID_NUMERICAL_MODES:
            raise ValueError(f"Unsupported numerical_mode: {self.numerical_mode!r}")
        self.numerical_stats: Dict[str, Dict[str, float]] = (
            {} if numerical_stats is None else {str(k): dict(v) for k, v in numerical_stats.items()}
        )
        self._fit_numerical_stats = (
            self.numerical_mode == "presence_norm_v2" and numerical_stats is None
        )
        self.fit_packets_per_flow = max(1, int(fit_packets_per_flow))
        self.ptg_root_mode = str(ptg_root_mode).strip().lower()
        if self.ptg_root_mode not in VALID_PTG_ROOT_MODES:
            raise ValueError(f"Unsupported ptg_root_mode: {self.ptg_root_mode!r}")
        self.sink_in_readout = bool(sink_in_readout)
        self.enforce_physical_only_batch = bool(enforce_physical_only_batch)
        self._presence_tensors: Dict[str, torch.Tensor] = {}
        self.packet_direction: torch.Tensor = torch.ones(len(dataframe), dtype=torch.int8)
        self.informative_packet_mask: torch.Tensor = torch.ones(len(dataframe), dtype=torch.bool)


        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)['field_embedding_config']
        with open(vocab_path, 'r') as f:
            self.vocab_maps = yaml.safe_load(f)

        # Physical fields are strictly constrained to YAML-defined fields that
        # also exist in current CSV schema.
        self.yaml_defined_fields = set(self.config.keys())
        self.csv_fields = set(dataframe.columns)
        self.physical_fields = self.yaml_defined_fields.intersection(self.csv_fields)

        # Helpful diagnostics: protocol-like CSV columns excluded by whitelist.
        protocol_like_prefixes = ('eth.', 'ip.', 'tcp.', 'tls.')
        csv_protocol_like = {
            c for c in self.csv_fields
            if isinstance(c, str) and c.startswith(protocol_like_prefixes)
        }
        excluded_protocol_like = sorted(list(csv_protocol_like - self.physical_fields))
        print(
            f" -> Physical field whitelist active: YAML∩CSV = "
            f"{len(self.physical_fields)} fields."
        )
        if excluded_protocol_like:
            preview = ", ".join(excluded_protocol_like[:10])
            suffix = " ..." if len(excluded_protocol_like) > 10 else ""
            print(
                f" -> Excluded protocol-like CSV fields not in YAML: "
                f"{len(excluded_protocol_like)} ({preview}{suffix})"
            )
        print(
            f" -> Virtual sink: enabled={self.enable_virtual_sink}, "
            f"name={self.virtual_sink_name}"
        )
        self.labels = torch.tensor(dataframe['label_id'].values, dtype=torch.long)
        # Keep per-packet flow id for flow-level loss/evaluation aggregation.
        if 'stream_id' in dataframe.columns:
            normalized_stream_ids = dataframe['stream_id'].fillna('__MISSING_STREAM__').astype(str)
            flow_codes, _ = pd.factorize(
                normalized_stream_ids,
                sort=False
            )
            self.flow_ids = torch.tensor(flow_codes, dtype=torch.long)
            self.packet_positions = torch.tensor(
                normalized_stream_ids.groupby(normalized_stream_ids, sort=False)
                .cumcount()
                .to_numpy(),
                dtype=torch.long,
            )
        else:
            self.flow_ids = torch.arange(len(dataframe), dtype=torch.long)
            self.packet_positions = torch.zeros(len(dataframe), dtype=torch.long)
        self.TORCH_LONG_MAX = torch.iinfo(torch.long).max
        # self.decimal_fields = {'tcp.stream'}

        # --- ?! ?!!?---
        
        # 1. ?(YAML type ?'categorical')
        self.port_fields = {'tcp.srcport', 'tcp.dstport'}
        
        # 2. ?(in -> ndex)
        port_bin_vocab = {
            0: 0, # Bin 0: Unknown/NaN/Port 0
            1: 1, # Bin 1: Well-Known (1-1023)
            2: 2, # Bin 2: Registered (1024-49151)
            3: 3  # Bin 3: Ephemeral (49152+)
        }
        
        # 3.  self.vocab_maps
        print(" -> Injecting semantic port binning vocabulary...")
        for field in self.port_fields:
            self.vocab_maps[field] = port_bin_vocab
            
        # --- ?! ?!!?---
        # (?YAML ?tcp.stream ?type ?'numerical')
        self.decimal_fields = {'tcp.stream'} 
        
        # --- [!!  !!] ---

        # --- 2. ?(Schema) --- 
        all_available_fields = set(dataframe.columns)
        # IMPORTANT: experts can only consume physical fields from YAML∩CSV.
        eligible_fields = set(self.physical_fields)
        eth_fields = {f for f in eligible_fields if f.startswith('eth.')}
        ip_fields = {f for f in eligible_fields if f.startswith('ip.')}
        tcp_core_fields = {f for f in eligible_fields if f.startswith('tcp.') and 'options' not in f} 
        # ip_fields = {f for f in all_available_fields if f.startswith('ip.') and 'payload' not in f}

        if not use_mac_address: 
            eth_fields_to_ignore = {'eth.src', 'eth.dst'} 
            eth_fields_cleaned = eth_fields - eth_fields_to_ignore
        else: 
            eth_fields_cleaned = eth_fields

        # ?! ?IP ?!!?
        if not use_ip_address: 
            ip_fields_to_ignore = {'ip.src', 'ip.dst'} 
            ip_fields_cleaned = ip_fields - ip_fields_to_ignore
        else: 
            ip_fields_cleaned = ip_fields

        if not use_port: 
            tcp_core_fields_cleaned = tcp_core_fields - self.port_fields 
            print("Port addresses are not included in this run !!!")
        else: 
            tcp_core_fields_cleaned = tcp_core_fields
        
        # ?
        self.expert_definitions = {
            # 'eth': {f for f in all_available_fields if f.startswith('eth.')},
            'eth': eth_fields_cleaned,
            # 'ip': {f for f in all_available_fields if f.startswith('ip.')},
            'ip': ip_fields_cleaned, 
            # 'tcp_core': {f for f in all_available_fields if f.startswith('tcp.') and 'options' not in f},
            'tcp_core': tcp_core_fields_cleaned, 
            # 'tcp_core': {f for f in all_available_fields if f.startswith('tcp.') and 'options' not in f 
            #                 and 'payload' not in f
            #                 and 'segment_data' not in f},
            'tcp_options': {f for f in eligible_fields if f.startswith('tcp.options.')},
            'tls_record': {f for f in eligible_fields if f.startswith('tls.record.')},
            'tls_handshake': {f for f in eligible_fields if f.startswith('tls.handshake.')},
            'tls_x509': {f for f in eligible_fields if f.startswith('tls.x509')}
            # ... ?
        }
        # self.flow_feature_names = ['flow_avg_len', 'flow_std_len', 'flow_pkt_count']
        self.flow_feature_names = [f for f in dataframe.columns if f.startswith('flow_')]

        print(f"Now we have flow features: {self.flow_feature_names}.")

        # ADD: for Ablation
        # layer -> experts ?tcp/tls ?
        self.layer_to_experts = {
            "eth": ["eth"],
            "ip": ["ip"],
            "tcp": ["tcp_core", "tcp_options"],
            "tls": ["tls_record", "tls_handshake", "tls_x509"],
        }
        
        # enabled_layers ?["tcp", "tls"]one 
        if enabled_layers is not None:
            enabled = set()
            for layer in enabled_layers:
                enabled.update(self.layer_to_experts.get(layer, []))
        
            # ?expert_definitions
            self.expert_definitions = {
                name: fields
                for name, fields in self.expert_definitions.items()
                if name in enabled
            }

        # --- 3. ?---
        print("Pre-calculating graph structures for each expert...")
        self.expert_graphs = {}
        # DataFrame?
        self.all_feature_cols_to_process = set() 
        
        if self.distilled_graph_spec_path is not None:
            self._load_distilled_expert_graphs(self.distilled_graph_spec_path)
        else:
            for name, expert_fields in self.expert_definitions.items():
                # chemataFrame?
                real_nodes_for_expert = sorted(list(expert_fields.intersection(self.physical_fields)))
                if not real_nodes_for_expert:
                    print(f" -> Warning: expert '{name}' has no matched fields in dataframe. Skipping.")
                    continue

                ptree = compile_expert_ptg_hierarchy(
                    real_nodes_for_expert,
                    backbone_mode=self.backbone_mode,
                    ptg_root_mode=self.ptg_root_mode,
                )
                
                ptree_nodes = set(ptree.keys())
                for children in ptree.values(): 
                    ptree_nodes.update(children)
                ptree_nodes.update(real_nodes_for_expert)
                ptree_nodes.discard('statistics')
                if self.enable_virtual_sink:
                    ptree_nodes.add(self.virtual_sink_name)
                
                all_nodes_for_expert = sorted(list(ptree_nodes))
                field_to_node_idx = {n: i for i, n in enumerate(all_nodes_for_expert)}
                edge_index = self._create_edge_index_from_tree(ptree, field_to_node_idx)
                h_edge_count = int(edge_index.shape[1])
                if self.enable_virtual_sink:
                    edge_index = self._augment_edge_index_with_virtual_sink(
                        edge_index=edge_index,
                        field_to_node_idx=field_to_node_idx,
                        all_nodes=all_nodes_for_expert,
                    )
                node_roles, readout_indices = build_node_roles_and_readout(
                    all_nodes_for_expert,
                    real_nodes_for_expert,
                    virtual_sink_name=self.virtual_sink_name,
                    sink_in_readout=self.sink_in_readout,
                )
                named_edges = sorted(
                    (all_nodes_for_expert[int(a)], all_nodes_for_expert[int(b)])
                    for a, b in edge_index.t().tolist()
                )
                topology_hash = hashlib.sha256(
                    json.dumps(
                        {"nodes": all_nodes_for_expert, "edges": named_edges, "readout": readout_indices},
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
                
                self.expert_graphs[name] = {
                    'real_nodes': real_nodes_for_expert,
                    'all_nodes': all_nodes_for_expert,
                    'field_to_node_idx': field_to_node_idx,
                    'edge_index': edge_index,
                    'node_roles': node_roles,
                    'readout_node_indices': readout_indices,
                    'enforce_node_roles': self.enforce_physical_only_batch,
                    'hierarchy_directed_edges': h_edge_count,
                    'topology_hash': topology_hash,
                }
                # ?
                self.all_feature_cols_to_process.update(real_nodes_for_expert)

        if self.use_flow_features: 
            print("Flow features enabled. Adding to processing list.")
            self.all_feature_cols_to_process.update(self.flow_feature_names)
        else:
            print("Flow features disabled.")

        self.expert_names = sorted(list(self.expert_graphs.keys()))
        self.expert_name_to_idx = {name: i for i, name in enumerate(self.expert_names)}
        self.expert_presence_cache = self._build_expert_presence_cache(dataframe)

        # --- 4. ataFrame ---
        print(f"Pre-processing all {len(self.all_feature_cols_to_process)} columns...")
        self.processed_df = self._preprocess_all(dataframe)
        print("Dataset initialization complete.")

        # ?
        self._preload_to_tensors()
        print("Dataset initialization complete.")

        # # ==================== ?!  !!?====================
        # print("\nPre-caching all items into RAM. This may take several minutes...")
        # # 
        # # init__?
        # #
        # self.data_cache = []
        # for idx in tqdm(range(len(self.labels)), desc="Caching data items"):
        #     # ?"? ?
        #     self.data_cache.append(self._create_data_dict(idx))

        # print(f"Caching complete. {len(self.data_cache)} items loaded into RAM.")
        # # ====================================================================

        
    def _load_distilled_expert_graphs(self, spec_path: str) -> None:
        import json
        if not os.path.exists(spec_path):
            raise FileNotFoundError(f"Distilled graph spec not found: {spec_path}")
        print(f" -> Loading distilled graph spec: {spec_path}")
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        graphs = spec.get("expert_graphs", {})
        if not isinstance(graphs, dict) or len(graphs) == 0:
            raise RuntimeError("Invalid distilled graph spec: missing expert_graphs")

        for name, g in graphs.items():
            all_nodes = [str(x) for x in g.get("all_nodes_distilled", g.get("all_nodes", []))]
            if len(all_nodes) == 0:
                continue
            real_nodes = [str(x) for x in g.get("real_nodes_distilled", g.get("real_nodes", []))]
            if len(real_nodes) == 0:
                real_nodes = sorted([n for n in all_nodes if n in self.physical_fields])

            field_to_node_idx = {n: i for i, n in enumerate(all_nodes)}

            edge_list = g.get("edge_index_distilled", g.get("edge_index", []))
            edge_index = torch.tensor(edge_list, dtype=torch.long)
            if edge_index.ndim != 2:
                raise RuntimeError(f"Invalid edge_index shape in distilled spec for expert {name}")
            if edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
                edge_index = edge_index.t().contiguous()
            if edge_index.shape[0] != 2:
                raise RuntimeError(
                    f"Invalid edge_index shape in distilled spec for expert {name}: {tuple(edge_index.shape)}"
                )

            real_nodes_filtered = sorted(list(set(real_nodes).intersection(self.physical_fields)))
            if len(real_nodes_filtered) == 0:
                print(f" -> Warning: distilled expert '{name}' has no matched physical nodes. Skipping.")
                continue

            node_roles, readout_indices = build_node_roles_and_readout(
                all_nodes,
                real_nodes_filtered,
                virtual_sink_name=self.virtual_sink_name,
                sink_in_readout=self.sink_in_readout,
            )
            if isinstance(g.get("node_roles"), dict):
                for k, v in g["node_roles"].items():
                    if str(k) in node_roles:
                        node_roles[str(k)] = str(v)
            if isinstance(g.get("readout_node_indices"), list) and self.sink_in_readout:
                cand = [int(i) for i in g["readout_node_indices"] if 0 <= int(i) < len(all_nodes)]
                if cand:
                    readout_indices = cand
            named_edges = sorted(
                (all_nodes[int(a)], all_nodes[int(b)])
                for a, b in edge_index.t().tolist()
            )
            topology_hash = hashlib.sha256(
                json.dumps(
                    {"nodes": all_nodes, "edges": named_edges, "readout": readout_indices},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()

            self.expert_graphs[name] = {
                "real_nodes": real_nodes_filtered,
                "all_nodes": all_nodes,
                "field_to_node_idx": field_to_node_idx,
                "edge_index": edge_index.contiguous(),
                "node_roles": node_roles,
                "readout_node_indices": readout_indices,
                "enforce_node_roles": self.enforce_physical_only_batch,
                "topology_hash": topology_hash,
            }
            self.all_feature_cols_to_process.update(real_nodes_filtered)

    def _create_edge_index_from_tree(self, ptree: Dict[str, List[str]], field_to_node_idx: Dict[str, int]) -> torch.Tensor:
        """treedx?"""
        edge_list = []
        for parent, children in ptree.items(): 
            if parent in field_to_node_idx:
                parent_idx = field_to_node_idx[parent]
                for child in children:
                    if child in field_to_node_idx:
                        child_idx = field_to_node_idx[child]
                        edge_list.append([child_idx, parent_idx])
                        edge_list.append([parent_idx, child_idx])
        if not edge_list: 
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    def _augment_edge_index_with_virtual_sink(
        self,
        edge_index: torch.Tensor,
        field_to_node_idx: Dict[str, int],
        all_nodes: List[str],
    ) -> torch.Tensor:
        """
        Add bidirectional edges between virtual sink and all other nodes.
        """
        sink_idx = field_to_node_idx.get(self.virtual_sink_name)
        if sink_idx is None:
            return edge_index

        sink_edges: List[List[int]] = []
        for n in all_nodes:
            if n == self.virtual_sink_name:
                continue
            ni = field_to_node_idx.get(n)
            if ni is None:
                continue
            sink_edges.append([sink_idx, ni])
            sink_edges.append([ni, sink_idx])

        if not sink_edges:
            return edge_index

        sink_edge_index = torch.tensor(sink_edges, dtype=torch.long).t().contiguous()
        if edge_index.numel() == 0:
            return sink_edge_index
        return torch.cat([edge_index, sink_edge_index], dim=1).contiguous()

    def _field_present_series(self, df: pd.DataFrame, field_name: str) -> pd.Series:
        if field_name not in df.columns:
            return pd.Series(False, index=df.index)
        values = df[field_name]
        present = values.notna()
        if values.dtype == object:
            text = values.astype(str).str.strip().str.lower()
            missing_tokens = {"", "nan", "none", "null", "__oov__", "<nan>"}
            present = present & ~text.isin(missing_tokens)
        return present.fillna(False)

    def _build_expert_presence_cache(self, df: pd.DataFrame) -> torch.Tensor:
        if not self.expert_names:
            return torch.empty((len(df), 0), dtype=torch.float32)

        masks = []
        for expert_name in self.expert_names:
            graph_info = self.expert_graphs[expert_name]
            real_nodes = [n for n in graph_info.get("real_nodes", []) if n in df.columns]
            if not real_nodes:
                masks.append(torch.zeros(len(df), dtype=torch.float32))
                continue
            present = pd.Series(False, index=df.index)
            for field_name in real_nodes:
                present = present | self._field_present_series(df, field_name)
            masks.append(torch.from_numpy(present.to_numpy(dtype=np.float32)))
        return torch.stack(masks, dim=1).contiguous()
    
    def _preprocess_all(self, df: pd.DataFrame) -> pd.DataFrame:
        processed_data_dict: Dict[str, Any] = {}
        n_rows = len(df)
        counter_overrides: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if n_rows > 0:
            c_ov, info_mask, dir_sign = compute_packet_relative_numerical_columns(df, flow_col="stream_id")
            self.packet_direction = torch.from_numpy(dir_sign.astype(np.int8, copy=False))
            self.informative_packet_mask = torch.from_numpy(info_mask.astype(bool, copy=False))
            if self.counter_mode == "flow_relative_v2":
                counter_overrides = c_ov
        else:
            self.packet_direction = torch.zeros(0, dtype=torch.int8)
            self.informative_packet_mask = torch.zeros(0, dtype=torch.bool)

        fit_prefix_mask = (
            (self.packet_positions.numpy() < self.fit_packets_per_flow)
            if n_rows > 0
            else np.zeros(0, dtype=bool)
        )
        cols_to_process = sorted(list(self.all_feature_cols_to_process.intersection(df.columns)))

        for field_name in tqdm(cols_to_process, desc="Pre-processing columns"):
            if field_name in self.flow_feature_names:
                processed_data_dict[field_name] = pd.to_numeric(df[field_name], errors='coerce').fillna(0.0).astype(np.float32)
                continue

            if field_name not in self.config:
                continue

            fcfg = self.config[field_name]
            ftype = str(fcfg.get("type", ""))
            if ftype == "numerical" and (self.counter_mode == "flow_relative_v2" or self.numerical_mode == "presence_norm_v2"):
                if field_name in counter_overrides:
                    raw_rel, pres_mask = counter_overrides[field_name]
                    log_vals = np.log1p(np.clip(raw_rel, a_min=0.0, a_max=None)).astype(np.float32)
                else:
                    pres_mask = is_present_series(df[field_name]) if n_rows > 0 else np.zeros(0, dtype=bool)
                    encoded_series = encode_field_series(
                        field_name=field_name,
                        values=df[field_name],
                        field_config=fcfg,
                        vocab_maps=self.vocab_maps,
                        port_fields=self.port_fields,
                        decimal_fields=self.decimal_fields,
                        use_port=self.use_port,
                        torch_long_max=self.TORCH_LONG_MAX,
                        obfuscation_config=self.obfuscation_config,
                    )
                    log_vals = (
                        encoded_series.to_numpy(dtype=np.float32)
                        if encoded_series is not None
                        else np.zeros(n_rows, dtype=np.float32)
                    )
                if self.numerical_mode == "presence_norm_v2":
                    if n_rows > 0 and (self._fit_numerical_stats or field_name not in self.numerical_stats):
                        fit_mask = pres_mask & fit_prefix_mask
                        if not fit_mask.any():
                            fit_mask = pres_mask
                        self.numerical_stats[field_name] = fit_observed_log1p_stats(log_vals, fit_mask)
                    st = self.numerical_stats.get(field_name, {"mean": 0.0, "std": 1.0})
                    z_vals = standardize_observed_log1p(log_vals, pres_mask, st) if n_rows > 0 else np.zeros(0, dtype=np.float32)
                    self._presence_tensors[field_name] = torch.from_numpy(
                        np.stack([z_vals, pres_mask.astype(np.float32)], axis=1)
                        if n_rows > 0
                        else np.zeros((0, 2), dtype=np.float32)
                    )
                    processed_data_dict[field_name] = pd.Series(z_vals, index=df.index, dtype=np.float32)
                else:
                    processed_data_dict[field_name] = pd.Series(log_vals, index=df.index, dtype=np.float32)
                continue

            encoded = encode_field_series(
                field_name=field_name,
                values=df[field_name],
                field_config=fcfg,
                vocab_maps=self.vocab_maps,
                port_fields=self.port_fields,
                decimal_fields=self.decimal_fields,
                use_port=self.use_port,
                torch_long_max=self.TORCH_LONG_MAX,
                obfuscation_config=self.obfuscation_config,
            )
            if encoded is not None:
                processed_data_dict[field_name] = encoded
            else:
                print(f"{field_name}: {fcfg['type']}")

        return pd.DataFrame(processed_data_dict)

    # def _preprocess_all(self, df: pd.DataFrame) -> pd.DataFrame:
    #     """
    #     ?
    #     _init__taFrame?
    #     """
    #     processed_data_dict = {}
        
    #     # ?
    #     cols_to_process = sorted(list(self.all_feature_cols_to_process.intersection(df.columns)))
        
    #     for field_name in tqdm(cols_to_process, desc="Pre-processing columns"):
    #         # 1. ?(Flow Stats)
    #         if field_name in self.flow_feature_names:
    #             processed_data_dict[field_name] = pd.to_numeric(df[field_name], errors='coerce').fillna(0.0).astype(np.float32)
    #             continue
                
    #         # 2.  (GNN Node Features)
    #         if field_name not in self.config:
    #             continue # ?
            
    #         config = self.config[field_name]
    #         col_data = df[field_name]

    #         # if/elif?()
    #         if config['type'] in ['address_ipv4', 'address_mac']:
    #             field_type = config['type']
    #             processed_data_dict[field_name] = col_data.apply(lambda x: _preprocess_address(x, field_type))
            
    #         elif field_name in self.vocab_maps:
    #             vocab_map = self.vocab_maps[field_name]
    #             oov_index = vocab_map.get('__OOV__', 0) # OV=0
    #             # processed_data_dict[field_name] = col_data.fillna('__OOV__').astype(str).str.lower().str.replace('0x','').map(vocab_map).fillna(oov_index).astype(int)
    #             processed_data_dict[field_name] = col_data.fillna('__OOV__').astype(str).str.lower().str.replace('0x','').map(vocab_map).fillna(oov_index).astype(np.int32)
            
    #         # elif field_name == 'tcp.stream': #  decimal_fields
    #         #     processed_data_dict[field_name] = pd.to_numeric(col_data, errors='coerce').fillna(0).astype(int)
    #         # ?self.decimal_fields ?
    #         elif field_name in self.decimal_fields: 
    #             # processed_data_dict[field_name] = pd.to_numeric(col_data, errors='coerce').fillna(0).astype(int)
    #             processed_data_dict[field_name] = pd.to_numeric(col_data, errors='coerce').fillna(0).astype(np.int32)
            
    #         elif config['type'] in ['categorical', 'numerical']:
    #             def robust_hex_to_int(x):
    #                 if not pd.notna(x): return 0
    #                 try:
    #                     return min(int(str(x).split('.')[0], 16), self.TORCH_LONG_MAX)
    #                 except ValueError:
    #                     return 0
    #             # processed_data_dict[field_name] = col_data.apply(robust_hex_to_int)
    #             processed_data_dict[field_name] = col_data.apply(robust_hex_to_int).astype(np.int32)
            
    #     return pd.DataFrame(processed_data_dict)

    def __len__(self):
        return len(self.labels)

    def _get_batched_edge_index(
        self,
        base_edge_index: torch.Tensor,
        num_nodes_per_graph: int,
        batch_size: int,
    ) -> torch.Tensor:
        if base_edge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long)

        offsets = (
            torch.arange(batch_size, dtype=base_edge_index.dtype)
            .view(batch_size, 1, 1)
            * num_nodes_per_graph
        )
        repeated = base_edge_index.unsqueeze(0) + offsets
        return repeated.permute(1, 0, 2).reshape(2, -1).contiguous()

    def _get_batch_structure(
        self,
        expert_name: str,
        graph_info: Dict[str, Any],
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (str(expert_name), int(batch_size))
        if self.static_batch_cache_size > 0 and key in self._batch_structure_cache:
            edge_index, batch_vec = self._batch_structure_cache.pop(key)
            self._batch_structure_cache[key] = (edge_index, batch_vec)
            return edge_index, batch_vec

        num_nodes_per_graph = len(graph_info['all_nodes'])
        edge_index = self._get_batched_edge_index(
            graph_info['edge_index'],
            num_nodes_per_graph=num_nodes_per_graph,
            batch_size=batch_size,
        )
        batch_vec = torch.arange(batch_size, dtype=torch.long).repeat_interleave(
            num_nodes_per_graph
        )
        if self.static_batch_cache_size > 0:
            self._batch_structure_cache[key] = (edge_index, batch_vec)
            while len(self._batch_structure_cache) > self.static_batch_cache_size:
                self._batch_structure_cache.popitem(last=False)
        return edge_index, batch_vec

    def collate_from_index(self, batch_indices: List[int]) -> Dict[str, Any]:
        """
        Build one batched `dict[str, Data]` from index list.
        """
        if len(batch_indices) == 0:
            return {}

        idx = torch.as_tensor(batch_indices, dtype=torch.long)
        batch_size = idx.numel()
        labels = self.labels.index_select(0, idx)
        flow_ids = self.flow_ids.index_select(0, idx)
        packet_positions = self.packet_positions.index_select(0, idx)
        batched: Dict[str, Any] = {}

        for expert_name, graph_info in self.expert_graphs.items():
            expert_tensors = self.tensor_cache[expert_name]
            feature_dict: Dict[str, torch.Tensor] = {}
            iter_nodes = (
                graph_info['real_nodes']
                if self.enforce_physical_only_batch
                else graph_info['all_nodes']
            )
            for field_name in iter_nodes:
                if field_name in expert_tensors:
                    feature_dict[field_name] = expert_tensors[field_name].index_select(0, idx)

            num_nodes_per_graph = len(graph_info['all_nodes'])
            batched_edge_index, batch_vec = self._get_batch_structure(
                expert_name,
                graph_info,
                batch_size,
            )

            batched[expert_name] = Data(
                edge_index=batched_edge_index,
                batch=batch_vec,
                y=labels,
                num_nodes=batch_size * num_nodes_per_graph,
                **feature_dict,
            )

        if self.use_flow_features:
            flow_cols = [
                self.flow_tensor_cache[f].index_select(0, idx)
                for f in self.flow_feature_names
            ]
            batched['flow_stats'] = torch.stack(flow_cols, dim=1).contiguous()
        batched['flow_ids'] = flow_ids
        batched['packet_positions'] = packet_positions
        batched['packet_dir'] = self.packet_direction.index_select(0, idx)
        batched['informative_mask'] = self.informative_packet_mask.index_select(0, idx)
        batched['expert_presence_mask'] = self.expert_presence_cache.index_select(0, idx)
        batched['expert_presence_names'] = list(self.expert_names)

        return batched


    def _preload_to_tensors(self):
        """
        ?Pandas DataFrame ?PyTorch Tensors?
        ?__getitem__ ?CPU ?
        """
        print("Converting dataframe columns to PyTorch tensors (Vectorization)...")
        self.tensor_cache = {} # ? {expert_name: {field_name: Tensor}}
        num_samples = len(self.processed_df)
        
        for expert_name, graph_info in self.expert_graphs.items():
            self.tensor_cache[expert_name] = {}
            all_nodes_list = graph_info['all_nodes']
            real_nodes_set = set(graph_info['real_nodes'])
            nodes_to_store = (
                graph_info['real_nodes']
                if self.enforce_physical_only_batch
                else all_nodes_list
            )
            
            for field_name in nodes_to_store:
                config = self.config.get(field_name, {})
                config_type = config.get('type', 'categorical')
                
                if field_name in real_nodes_set and field_name in self.processed_df.columns:
                    col_data = self.processed_df[field_name]
                    
                    if config_type in ['address_ipv4', 'address_mac']:
                        try:
                            data_tensor = torch.tensor(col_data.tolist(), dtype=torch.long)
                        except Exception:
                            dim = 4 if config_type == 'address_ipv4' else 6
                            data_tensor = torch.zeros((num_samples, dim), dtype=torch.long)

                    elif config_type == 'numerical':
                        if self.numerical_mode == "presence_norm_v2" and field_name in self._presence_tensors:
                            data_tensor = self._presence_tensors[field_name]
                        else:
                            values = col_data.fillna(0).values.astype(np.float32)
                            data_tensor = torch.from_numpy(values)
                        
                    else:
                        values = col_data.fillna(0).values.astype(np.int64)
                        data_tensor = torch.from_numpy(values)
                
                else:
                    if config_type == 'address_ipv4':
                        data_tensor = torch.zeros((num_samples, 4), dtype=torch.long)
                    elif config_type == 'address_mac':
                        data_tensor = torch.zeros((num_samples, 6), dtype=torch.long)
                    elif config_type == 'numerical':
                        if self.numerical_mode == "presence_norm_v2":
                            data_tensor = torch.zeros((num_samples, 2), dtype=torch.float32)
                        else:
                            data_tensor = torch.zeros((num_samples,), dtype=torch.float32)
                    else:
                        data_tensor = torch.zeros((num_samples,), dtype=torch.long)

                self.tensor_cache[expert_name][field_name] = data_tensor
        
        # ?Flow Features (?
        if self.use_flow_features:
            self.flow_tensor_cache = {}
            for f in self.flow_feature_names:
                col_data = self.processed_df[f]
                values = col_data.fillna(0).values.astype(np.float32)
                self.flow_tensor_cache[f] = torch.from_numpy(values)
                
        print("Vectorization complete. DataFrame memory can be released.")
        # ?DataFrame ?(?Tensor ?
        del self.processed_df
    def __getitem__(self, idx) -> int:
        """
        Return index only. Batch assembly is handled by `collate_from_index`.
        """
        return int(idx)
    
    # def __getitem__(self, idx) -> Dict[str, Any]:
    #     """
    #     ?
    #     ?
    #     """
    #     return self.data_cache[idx]


