# Pruned Traffic Trees v2 (PTT-v2)

Upgraded protocol-structured model family building upon **Pruned Traffic Trees: Native Semantic Compression with a Protocol-Structured Model Family for Encrypted Traffic Classification** (*IEEE INFOCOM 2027*), incorporating the protocol-tree compilation, SII-free causal relative field encoding, physical-only salience normalization, and multi-view directional flow readout advances from `PTGAMoEv2`.

PTT treats protocol-defined named fields and their native dissection hierarchy as explicit semantic units for both sparse execution and structural compression across a three-stage model family:
- **PTT-Full** ($d_F=128$): High-capacity protocol-tree source model combining padding-free flow-centric batching, protocol-presence-aware `gather–execute–scatter` sparse MoE execution, and flow-level contrastive self-supervised learning (SSL).
- **PTT-Distilled** ($d_D=32$): Structurally compressed classifier operating on **Distilled Protocol Tree Graphs (PTG-Ds)** built via physical-only temperature-normalized NGI salience and `TopK+k` ($K=5$) ancestor closure, initialized by structure-aligned channel projection.
- **PTT-Lite** ($d_L=20$): Compact deployment classifier preserving the PTG-D topology while narrowing hidden width via cross-stage channel projection (`128 -> 32 -> 20`) and flow-level logits knowledge distillation (KD).

---

## What Changed in `PTT-v2`

Compared with the frozen `PTT-Lite-INFOCOM` (`U1`) baseline, `PTT-v2` introduces four modular, backward-compatible upgrades while preserving `PTT`'s lightweight parameter budget and sparse execution speedups:

1. **M1 — SII-Free Causal Relative Counters & BatchNorm-Free Presence Numerical Embedding** (`utils/flow_counter_normalizer.py`, `models/FieldEmbedding.py`, `utils/ssl_augment.py`):
   - Infers packet direction $d_{i,t} \in \{+1,-1\}$ causally from TCP handshake / sequence-acknowledgment progress without IP addresses or ports, converting raw connection-random counters (`tcp.seq`, `tcp.seq_raw`, `tcp.ack`, `tcp.ack_raw`, `ip.id`, `tcp.options.timestamp`, `tsval`, `tsecr`, `sack_le`, `sack_re`) into modular flow-relative offsets.
   - Replaces `BatchNorm1d(1)` (which collapses missing fields with present zeros and suffers high variance on tiny sparse-expert subbatches) with `PresenceNumericalEmbedding` (`[z_norm, present_flag]` + learnable `missing_token`, standardized strictly on `train`-split observed working-set packets) and `explicit_token` Stage-A SSL masking.
2. **M2 — Expert-Subtree-Rooted PTG Compilation, Non-Readout Virtual Sink & Active-Field Pruning** (`utils/data_loader_ptga_le.py`, `utils/matrix_traffic_dataset.py`):
   - Contracts redundant global `"root"` and unary above-expert stubs so the 5 active experts root directly at `ip`, `tcp`, `tcp.options`, `tls.record`, and `tls.handshake` (shrinking Full PTG from `81/294` to `73/262` nodes/edges and PTG-D from `39/126` to `34/106`).
   - Excludes `__VIRTUAL_SINK__` from graph `MeanPool` readout (`sink_in_readout: false`), omits dummy zero tensors for abstract/sink nodes during PyG batching (`enforce_physical_only_batch: true`), and strips unreferenced field embedders on pruned `PTG-D` models (`prune_unused_field_embedders: true`).
3. **M3 — Physical-Only Temperature NGI Salience, Gate No-Decay Optimization & Sparse Router Stabilization** (`models/ProtocolTreeGAttention_le.py`, `models/SparseProtocolTreeGAttention.py`):
   - Computes temperature-sharpened NGI salience ($\tau=0.2$) strictly over `physical` protocol fields (`physical_temp_ngi_v2`), preventing `__VIRTUAL_SINK__` and abstract containers from occupying `Top-K` slots during `PTG-D` construction.
   - Exempts field gates, router biases, and embeddings from AdamW weight decay (`optimizer_no_decay_gates: true`, `gate_lr_multiplier: 0.4`, `field_gate_entropy_weight: 2e-5`) and applies presence-conditional router logit $z$-loss + active-expert utilization floor regularization.
4. **M4 — Width-Projectable 5-View Directional Flow Readout & Class-Balanced Focal Loss** (`DirectionAwareFlowReadout`, `ClassBalancedFocalLoss`):
   - Replaces uniform `mean_logits` pooling (where ~40% bare payload-free TCP ACKs dilute 1–2 TLS Handshake packets) with a lightweight, width-projectable 5-view directional & informative-packet pooling head (`max_all`, `max_client`, `max_server`, `max_early`, `mean_informative`) that projects cleanly across `128 -> 32 -> 20` channels, paired with zero-extra-parameter informative-packet auxiliary supervision and `ClassBalancedFocalLoss`.

### Paired Benchmark Highlights (`CSTNET-TLS1.3 D2`, `seed 42`, flow-disjoint & SII/`ip.id`-masked)

| Profile | Model | Params | Nodes / Edges | Effective GFLOPs/batch | Val Macro-F1 | Test Acc | Test Macro-F1 | CPU Speedup (`p50`) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`U1` (`v1-fixed`)** | `PTT-Full` ($d=128$) | 783,529 | 81 / 294 | 6.477 | 91.79% | 89.11% | 86.49% | 1.00× |
| | `PTT-Distilled` ($d=32$) | 57,341 | 39 / 126 | 0.219 | 90.45% | 87.68% | 84.83% | — |
| | `PTT-Lite` ($d=20$) | 25,973 | 39 / 126 | 0.094 | 88.87% | 86.53% | 85.27% | — |
| **`PTT-v2` (Locked)** | `PTT-Full` ($d=128$) | **817,643** | **73 / 262** | **6.591** | **98.01%** | **95.99%** | **95.17%** (+8.68 pp) | 1.00× (128.3 flows/s) |
| | `PTT-Distilled` ($d=32$) | **67,378** (-91.8%) | **34 / 106** | **0.190** (-97.1%) | **96.89%** | **94.27%** | **93.71%** (+8.88 pp) | **6.75×** (859.4 flows/s) |
| | `PTT-Lite` ($d=20$) | **35,158** (-95.7%) | **34 / 106** | **0.081** (-98.8%) | **93.34%** | **92.55%** | **90.58%** (+5.31 pp) | **7.88×** (997.0 flows/s) |

---

## Repository Structure

```text
├── Data/                                                # Static RFC/Wireshark field schemas & PCAP contracts
│   ├── fields_embedding_configs_v1.yaml                 # Field modality & embedding-width schema
│   ├── field_extract_config_*.yaml                      # Protocol field extraction configurations
│   └── pcap_field_contract_*.yaml                       # Contract-driven PCAP parser schemas
├── configs/
│   ├── unified_cross_dataset_ptt_v2_config.yaml         # Locked PTT-v2 master config (M1-M4 enabled)
│   ├── unified_cross_dataset_u1_config.yaml             # Legacy INFOCOM U1 baseline config (backward-compatible)
│   ├── cstnet_tls_core_v2_experiment_matrix.yaml        # CSTNET-TLS1.3 D0-D3 view & label contract
│   └── cipherspectrum_tls_core_v2_experiment_matrix.yaml # CipherSpectrum D2 cross-dataset view contract
├── docs/
│   └── ptt_v2_upgrade_plan.md                           # PTT-v2 architecture design & paired D2 ablation report
├── models/
│   ├── FieldEmbedding.py                                # Categorical, legacy BN & PresenceNumericalEmbedding + pruning
│   ├── ProtocolTreeGAttention_le.py                     # PTG-GAT experts, physical NGI, 5-view flow readout & CB-Focal
│   └── SparseProtocolTreeGAttention.py                  # Presence-aware grouped sparse MoE & router anti-collapse
├── utils/
│   ├── flow_counter_normalizer.py                       # SII-free causal direction, modular relative counters & log1p stats
│   ├── data_loader_ptga_le.py                           # Expert-subtree PTG compiler, node roles & physical-only batching
│   ├── matrix_traffic_dataset.py                        # Vectorized NPZ dataset with 2-channel presence numerical slices
│   ├── model_ready_cache.py                             # Canonical & K-specific NPZ cache builder (v1 & v2 fingerprints)
│   ├── u1_config_resolver.py                            # Unified YAML + D2 manifest resolver & stage snapshots
│   ├── unified_data_contract.py                         # Unified NPZ / CSV dataloader contract across all stages
│   ├── ptt_family_loader.py                             # Checkpoint-inferring Full / Distilled / Lite model loader
│   └── pcap_extract/                                    # Dual-engine (tshark_fields / native) PCAP extractor
├── preprocessing_pipeline_v2.py                         # Step 1a: Raw PCAPs -> structured field tables
├── prepare_tls_core_ablation_views.py                   # Step 1b: Build D2 view manifests & train-only vocabularies
├── build_model_ready_cache.py                           # Step 1c: Build vectorized NPZ model-ready cache (v1 or v2)
├── run_u1_experiment.py                                 # Primary CLI entrypoint (`e2e`, `eval`, `cpu-bench`, `snapshots`)
├── sparse_e2e_full_pipeline.py                          # PTT-Full -> PTG-D -> PTT-Distilled -> PTT-Lite pipeline
├── eval_sparse_moe_v0.py                                # Unified 3-model Accuracy, Macro-F1 & effective GFLOPs eval
├── cpu_sparse_moe_benchmark.py                          # Unified 3-model CPU p50/IQR latency & throughput benchmark
└── tests/                                               # Unit, CSV/NPZ parity & PTT-v2 upgrade test suite (58 tests)
```

---

## Requirements

- Python $\ge$ 3.10, PyTorch $\ge$ 2.1, PyTorch Geometric $\ge$ 2.5
- Wireshark CLI (`tshark` in `PATH`, optional when using `--engine native` in `preprocessing_pipeline_v2.py`)

```bash
pip install -r requirements.txt
```

---

## Unified Configuration & Entrypoints

All paths are **relative paths** and centralized in the YAML profile passed via `--u1-config`:

- **Recommended `PTT-v2` profile**: [`configs/unified_cross_dataset_ptt_v2_config.yaml`](configs/unified_cross_dataset_ptt_v2_config.yaml)
- **Legacy `U1` (`PTT-Lite-INFOCOM`) profile**: [`configs/unified_cross_dataset_u1_config.yaml`](configs/unified_cross_dataset_u1_config.yaml)

Edit the top-level `paths:` block in `configs/unified_cross_dataset_ptt_v2_config.yaml` (or override via `--data-root`, `--view-dir`, `--ready-cache-root`, `--output-root`, or env vars `PTT_DATA_ROOT`, `PTT_READY_CACHE_ROOT`, `PTT_OUTPUT_ROOT`):

```yaml
paths:
  data_root: ./data/processed
  model_ready_cache_root: ./data/processed/model_ready_cache_v2
  views_root: ./data/processed/reports
  output_root: ./outputs_ptt_v2
  field_config_path: ./Data/fields_embedding_configs_v1.yaml
  field_contract_path: ./Data/pcap_field_contract_tls_core_v3.yaml
```

---

## End-to-End `PTT-v2` Workflow

### 1. PCAP Preprocessing, D2 View Manifests & `PTT-v2` NPZ Cache

```bash
# 1a) Extract protocol fields from raw PCAPs (only needed when starting from raw PCAPs)
python preprocessing_pipeline_v2.py \
  --dataset-name cstnet_tls_1.3_tls_core_v2 \
  --raw-data-root ./data/raw/cstnet_tls_1.3 \
  --output-root ./data/extracted \
  --extract-config Data/field_extract_config_tls_core_v2.yaml \
  --field-contract Data/pcap_field_contract_tls_core_v3.yaml \
  --engine tshark_fields

# 1b) Build D2 view manifest and train-only categorical vocabularies
python prepare_tls_core_ablation_views.py \
  --data-root ./data/processed \
  --matrix configs/cstnet_tls_core_v2_experiment_matrix.yaml \
  --lean-reference-split ./data/processed/datasets_split/cstnet_tls_1.3 \
  --old-reference-split ./data/processed/datasets_split/cstnet_tls_1.3 \
  --output-dir ./data/processed/reports/cstnet_tls_1.3_tls_core_v2_ablation_views

# 1c) Build PTT-v2 vectorized NPZ model-ready cache (causal relative counters + train-observed log1p stats)
python build_model_ready_cache.py \
  --dataset-name cstnet_tls_1.3_tls_core_v2 \
  --root-path ./data/processed \
  --view-manifest ./data/processed/reports/cstnet_tls_1.3_tls_core_v2_ablation_views/D2_manifest.json \
  --cache-root ./data/processed/model_ready_cache_v2 \
  --packets-per-flow 32 \
  --selection-policy first_n \
  --counter-mode flow_relative_v2 \
  --numerical-mode presence_norm_v2
```

### 2. Unified Training (`PTT-Full` $\to$ `PTG-D` $\to$ `PTT-Distilled` $\to$ `PTT-Lite`)

`run_u1_experiment.py` is the unified CLI entrypoint for configuration snapshots, end-to-end training, three-model evaluation, and CPU latency benchmarking:

```bash
# Preview and export per-stage PTT-v2 config snapshots without training
python run_u1_experiment.py snapshots \
  --u1-config configs/unified_cross_dataset_ptt_v2_config.yaml \
  --dataset cstnet_tls_1.3_tls_core_v2

# Single-seed or multi-seed end-to-end PTT-v2 training
python run_u1_experiment.py e2e \
  --u1-config configs/unified_cross_dataset_ptt_v2_config.yaml \
  --dataset cstnet_tls_1.3_tls_core_v2 \
  --seeds 42 43 44
```

All `PTT-v2` modules can also be toggled individually from the CLI for controlled ablations:
- **M1**: `--counter-mode {legacy_raw,flow_relative_v2}`, `--numerical-mode {legacy_bn,presence_norm_v2}`, `--ssl-mask-semantics {zero_legacy,explicit_token}`
- **M2**: `--ptg-root-mode {legacy_global_root,expert_subtree_root_v2}`, `--sink-in-readout {true,false}`, `--enforce-physical-only-batch {true,false}`, `--prune-unused-field-embedders {true,false}`
- **M3**: `--ngi-salience-mode {legacy_all_sigmoid,physical_temp_ngi_v2}`, `--ngi-temperature 0.2`, `--optimizer-no-decay-gates {true,false}`, `--gate-lr-multiplier 0.4`, `--field-gate-entropy-weight 2e-5`, `--router-z-weight 0.005`, `--router-floor-weight 0.20`
- **M4**: `--flow-readout-mode {legacy_mean_logits,direction_5view_v2}`, `--flow-loss-mode {ce,class_balanced_focal}`, `--informative-packet-aux-weight 0.25`, `--kd-alpha 0.50`, `--lite-l2-lr 4e-4`

### 3. Unified Three-Model Evaluation & CPU Latency Benchmarking

`eval` and `cpu-bench` automatically load `<run_dir>/run_config.json` (preserving all `PTT-v2` graph, counter, numerical, and flow-readout modes across `PTT-Full`, `PTT-Distilled`, and `PTT-Lite`):

```bash
# Flow-level Accuracy, Macro-F1, parameter counts, and effective executed-expert GFLOPs
python run_u1_experiment.py eval \
  --u1-config configs/unified_cross_dataset_ptt_v2_config.yaml \
  --run-dir ./outputs_ptt_v2/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline/<timestamp> \
  --models full distilled lite

# CPU p50 [IQR] macro-batch latency (ms/batch) and throughput (flows/s) across all 3 models
python run_u1_experiment.py cpu-bench \
  --u1-config configs/unified_cross_dataset_ptt_v2_config.yaml \
  --run-dir ./outputs_ptt_v2/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline/<timestamp> \
  --models full distilled lite \
  --cpu-threads 4 --warmup-steps 20 --bench-steps 100
```

### 4. Verification Tests

Run the full dataset-free unit, CSV/NPZ parity, and `PTT-v2` upgrade test suite:

```bash
pytest -q
```

---

## Citation

```bibtex
@inproceedings{luo2027ptt,
  title={Pruned Traffic Trees: Native Semantic Compression with a Protocol-Structured Model Family for Encrypted Traffic Classification},
  author={Luo, Yuantu and Tao, Jun and Xu, Xiangyu and Yu, Linxiao and Li, Kangying},
  booktitle={IEEE INFOCOM 2027 - IEEE Conference on Computer Communications},
  year={2027}
}
```
