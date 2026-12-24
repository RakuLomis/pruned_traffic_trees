# Pruned Traffic Trees (PTT)

Official implementation of **Pruned Traffic Trees: Native Semantic Compression with a Protocol-Structured Model Family for Encrypted Traffic Classification** (*IEEE INFOCOM 2027*).

PTT treats protocol-defined named fields and their native dissection hierarchy as explicit semantic units for both sparse execution and structural compression across a three-stage model family:
- **PTT-Full**: High-capacity protocol-tree source model ($d_F=128$) combining padding-free flow-centric batching, protocol-presence-aware `gather–execute–scatter` sparse MoE execution, and flow-level contrastive self-supervised learning (SSL).
- **PTT-Distilled**: Structurally compressed classifier ($d_D=32$) operating on **Distilled Protocol Tree Graphs (PTG-Ds)** built via gate-derived Normalized Field Salience (NFS) and `TopK+k` ($K=5$) ancestor closure (`Algorithm 1`), initialized by structure-aligned channel projection.
- **PTT-Lite**: Compact deployment classifier ($d_L=20$) preserving the PTG-D topology while further narrowing hidden representation width via cross-stage channel projection and flow-level logits knowledge distillation (KD).

---

## Repository Structure

```text
├── Data/                                              # Static RFC/Wireshark field schemas & PCAP contracts
│   ├── fields_embedding_configs_v1.yaml               # Field modality & embedding-width schema
│   ├── field_extract_config_*.yaml                    # Protocol field extraction configurations
│   └── pcap_field_contract_*.yaml                     # Contract-driven PCAP parser schemas
├── configs/
│   ├── unified_cross_dataset_u1_config.yaml           # Unified path, U1 training & paper default hyperparameters
│   ├── cstnet_tls_core_v2_experiment_matrix.yaml      # CSTNET-TLS1.3 D0-D3 view & label contract
│   └── cipherspectrum_tls_core_v2_experiment_matrix.yaml # CipherSpectrum D2 cross-dataset view contract
├── models/
│   ├── FieldEmbedding.py                              # Heterogeneous protocol-field embedding module
│   ├── ProtocolTreeGAttention_le.py                   # Per-expert PTG-GAT backbone & dense MoE
│   └── SparseProtocolTreeGAttention.py                # Presence-aware grouped sparse MoE execution
├── utils/
│   ├── u1_config_resolver.py                          # Unified U1 + D2 manifest resolver & stage snapshots
│   ├── unified_data_contract.py                       # Unified NPZ / CSV dataloader contract across all stages
│   ├── ptt_family_loader.py                           # Unified Full / Distilled / Lite artifact & model loader
│   ├── pcap_extract/                                  # Dual-engine (tshark_fields / native) PCAP extractor
│   └── ...                                            # Flow-centric batching, ready-cache, SSL & metrics utilities
├── preprocessing_pipeline_v2.py                       # Step 1a: Raw PCAPs -> structured field tables
├── prepare_tls_core_ablation_views.py                 # Step 1b: Build D2 view manifests & train-only vocabularies
├── build_model_ready_cache.py                         # Step 1c: Build vectorized NPZ model-ready cache
├── run_u1_experiment.py                               # Unified CLI for E2E training, 3-model eval & CPU benchmark
├── sparse_e2e_full_pipeline.py                        # U1-driven PTT-Full -> PTG-D -> PTT-Distilled -> PTT-Lite
├── run_tls_core_ablation_multiseed.py                 # Multi-seed PTT-Full (Stage A SSL + Stage B) runner
├── eval_sparse_moe_v0.py                              # Unified 3-model Accuracy, Macro-F1 & effective GFLOPs eval
├── cpu_sparse_moe_benchmark.py                        # Unified 3-model CPU p50/IQR latency & throughput benchmark
└── tests/                                             # Dataset-free unit & CSV/NPZ parity test suite
```

---

## Requirements

- Python $\ge$ 3.10, PyTorch $\ge$ 2.1, PyTorch Geometric $\ge$ 2.5
- Wireshark CLI (`tshark` in `PATH`, optional when using `--engine native` in `preprocessing_pipeline_v2.py`)

```bash
pip install -r requirements.txt
```

---

## Unified Path & Hyperparameter Configuration

All paths in this repository are **relative paths** and centralized in a single file:

- **Edit local paths here**: `configs/unified_cross_dataset_u1_config.yaml` (top-level `paths:` block):
  ```yaml
  paths:
    data_root: ./data/processed
    model_ready_cache_root: ./data/processed/model_ready_cache
    views_root: ./data/processed/reports
    output_root: ./outputs
    field_config_path: ./Data/fields_embedding_configs_v1.yaml
    field_contract_path: ./Data/pcap_field_contract_tls_core_v3.yaml
  ```
- You can either modify `paths:` directly in `configs/unified_cross_dataset_u1_config.yaml`, set environment variables (`PTT_DATA_ROOT`, `PTT_READY_CACHE_ROOT`, `PTT_OUTPUT_ROOT`), or pass CLI overrides (`--data-root`, `--view-dir`, `--ready-cache-root`, `--output-root`) to any entrypoint.
- Paper main-table default hyperparameters (`d_F=128`, `K=5`, `d_D=32`, `d_L=20`, `lambda_emb=0.0`, `tau_KD=2.0`, `lambda_KD=0.10` on CSTNET-TLS1.3 and `0.05` on CipherSpectrum, Stage A `BF16`, `NPZ` backend, dynamic working set, and `D2` view audit) are applied automatically from `configs/unified_cross_dataset_u1_config.yaml`.
- Every run exports effective per-stage configuration snapshots and SHA-256 input fingerprints to `<run_dir>/config_snapshots/`.

---

## End-to-End Experimental Workflow

### 1. PCAP Preprocessing, D2 View Manifests & NPZ Model-Ready Cache

```bash
# 1) Extract protocol fields from raw PCAPs (supports --engine tshark_fields or --engine native)
python preprocessing_pipeline_v2.py \
  --dataset-name cstnet_tls_1.3_tls_core_v2 \
  --raw-data-root ./data/raw/cstnet_tls_1.3 \
  --output-root ./data/extracted \
  --extract-config Data/field_extract_config_tls_core_v2.yaml \
  --field-contract Data/pcap_field_contract_tls_core_v3.yaml \
  --engine tshark_fields

# 2) Build D2 view manifest and train-only categorical vocabularies
python prepare_tls_core_ablation_views.py \
  --data-root ./data/processed \
  --matrix configs/cstnet_tls_core_v2_experiment_matrix.yaml \
  --lean-reference-split ./data/processed/datasets_split/cstnet_tls_1.3 \
  --old-reference-split ./data/processed/datasets_split/cstnet_tls_1.3 \
  --output-dir ./data/processed/reports/cstnet_tls_1.3_tls_core_v2_ablation_views

# 3) Build vectorized NPZ model-ready cache for fast Full / Distilled / Lite loading
python build_model_ready_cache.py --help
```

### 2. Unified Training (`PTT-Full` $\to$ `PTG-D` $\to$ `PTT-Distilled` $\to$ `PTT-Lite`)

Run the complete U1 pipeline via the unified orchestrator `run_u1_experiment.py` (or directly via `sparse_e2e_full_pipeline.py`):

```bash
# Preview and export per-stage U1 config snapshots without training
python run_u1_experiment.py snapshots --dataset cstnet_tls_1.3_tls_core_v2

# Single-seed or multi-seed end-to-end training on CSTNET-TLS1.3 (or CipherSpectrum_tls_core_v2)
python run_u1_experiment.py e2e \
  --dataset cstnet_tls_1.3_tls_core_v2 \
  --seeds 42 43 44

# Equivalent single-run invocation via sparse_e2e_full_pipeline.py
python sparse_e2e_full_pipeline.py --dataset CipherSpectrum_tls_core_v2 --seed 42
```

### 3. Unified Three-Model Evaluation & CPU Latency Benchmarking

Evaluate `PTT-Full` ($d_F=128$, Full PTG), `PTT-Distilled` ($d_D=32$, PTG-D), and `PTT-Lite` ($d_L=20$, PTG-D) under identical `D2` NPZ inputs, vocabularies, and macro-batch ($N_{\mathcal{B}}=32, P=32$) sparse execution:

```bash
# Flow-level Accuracy, Macro-F1, parameter counts, and effective executed-expert GFLOPs
python run_u1_experiment.py eval \
  --run-dir ./outputs/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline/<timestamp> \
  --models full distilled lite

# CPU p50 [IQR] macro-batch latency (ms/batch) and throughput (flows/s) across all 3 models
python run_u1_experiment.py cpu-bench \
  --run-dir ./outputs/cstnet_tls_1.3_tls_core_v2/sparse_e2e_full_pipeline/<timestamp> \
  --models full distilled lite \
  --cpu-threads 4 --warmup-steps 20 --bench-steps 100
```

`eval_sparse_moe_v0.py` and `cpu_sparse_moe_benchmark.py` also accept the exact same `--run-dir` and `--models` flags directly.

### 4. Verification Tests

Run the dataset-free unit and CSV/NPZ parity test suite:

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
