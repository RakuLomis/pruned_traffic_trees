# Pruned Traffic Trees (PTT)

Official implementation of **Pruned Traffic Trees: Native Semantic Compression with a Protocol-Structured Model Family for Encrypted Traffic Classification** (*IEEE INFOCOM 2027*).

PTT treats protocol-defined named fields and their native dissection hierarchy as explicit semantic units for both sparse execution and structural compression across a three-stage model family:
- **PTT-Full**: High-capacity protocol-tree source model combining padding-free flow-centric batching, protocol-presence-aware `gather–execute–scatter` sparse MoE execution, and flow-level contrastive self-supervised learning (SSL).
- **PTT-Distilled**: Structurally compressed classifier operating on **Distilled Protocol Tree Graphs (PTG-Ds)** built via gate-derived Normalized Field Salience (NFS) and `TopK+k` ancestor closure (`Algorithm 1`), initialized by structure-aligned channel projection.
- **PTT-Lite**: Compact deployment classifier preserving the PTG-D topology while further narrowing hidden representation width via cross-stage channel projection and flow-level logits knowledge distillation (KD).

---

## Repository Structure

```text
├── Data/                                    # Static RFC/Wireshark field schemas & PCAP extraction contracts
│   ├── fields_embedding_configs_v1.yaml     # Field modality & embedding-width schema
│   ├── field_extract_config_*.yaml          # Protocol field extraction configurations
│   └── pcap_field_contract_*.yaml           # Contract-driven PCAP parser schemas
├── configs/
│   └── unified_cross_dataset_u1_config.yaml # Cross-dataset training & hyperparameter contract
├── models/
│   ├── FieldEmbedding.py                    # Heterogeneous protocol-field embedding module
│   ├── ProtocolTreeGAttention_le.py         # Per-expert PTG-GAT backbone & dense MoE
│   └── SparseProtocolTreeGAttention.py      # Presence-aware grouped sparse MoE execution
├── utils/
│   ├── pcap_extract/                        # Dual-engine (tshark_fields / native) PCAP extractor
│   └── ...                                  # Flow-centric batching, ready-cache, SSL & metrics utilities
├── preprocessing_pipeline_v2.py             # Step 1: Raw PCAPs -> structured field tables
├── build_split_from_pcap.py                 # Step 1b: Flow-disjoint dataset splitting & SII masking
├── generate_embedding_vocab.py              # Step 1c: Train-only categorical vocabulary builder
├── build_model_ready_cache.py               # Step 1d: Vectorized NPZ model-ready cache builder
├── run_tls_core_ablation_multiseed.py       # Step 2a: Multi-seed PTT-Full (Stage A SSL + Stage B) CLI
├── sparse_e2e_full_pipeline.py              # Step 2b: End-to-end PTT-Full -> PTG-D -> Distilled -> Lite
├── build_distilled_ptg.py                   # Standalone TopK+k PTG-D closure compiler
├── train_lite_joint_kd.py                   # Standalone Distilled -> Lite projection & logits KD
├── eval_sparse_moe_v0.py                    # Step 3a: Accuracy, Macro-F1 & effective GFLOPs evaluation
├── cpu_sparse_moe_benchmark.py              # Step 3b: CPU macro-batch p50/IQR latency & throughput benchmark
└── tests/                                   # Dataset-free unit tests for PTG, sparse MoE, SSL & caches
```

---

## Requirements

- Python $\ge$ 3.10, PyTorch $\ge$ 2.1, PyTorch Geometric $\ge$ 2.5
- Wireshark CLI (`tshark` in `PATH`, optional when using `--engine native` in `preprocessing_pipeline_v2.py`)

```bash
pip install -r requirements.txt
```

---

## End-to-End Experimental Workflow

### 1. PCAP Preprocessing, Flow-Disjoint Splitting & Model-Ready Cache

Extract structured protocol-field CSVs from raw PCAP directories, construct flow-disjoint and SII-masked train/validation/test splits, fit categorical vocabularies strictly on the training split, and build fast `.npz` model-ready caches:

```bash
# 1) Extract protocol fields from raw PCAPs (supports --engine tshark_fields or --engine native)
python preprocessing_pipeline_v2.py \
  --dataset-name cstnet_tls_1.3 \
  --raw-data-root ./data/raw/cstnet_tls_1.3 \
  --output-root ./data/extracted \
  --extract-config Data/field_extract_config_tls_core_v2.yaml \
  --field-contract Data/pcap_field_contract_tls_core_v3.yaml \
  --engine tshark_fields

# 2) Prepare flow-disjoint & SII-masked splits and training vocabularies
python prepare_flow_stratified_experiment.py --help
python generate_embedding_vocab.py --help

# 3) Build dynamic NPZ model-ready cache for fast training
python build_model_ready_cache.py --help
```

### 2. Source Model Training (`PTT-Full`) & Structural Compression (`PTT-Distilled` $\to$ `PTT-Lite`)

Train **PTT-Full** across multiple seeds using the unified configuration contract (`configs/unified_cross_dataset_u1_config.yaml`), or execute the complete **PTT-Full $\to$ PTG-D (`TopK+k`) $\to$ PTT-Distilled $\to$ PTT-Lite** compression pipeline:

```bash
# Standardized multi-seed PTT-Full training (Stage A flow-level SSL + Stage B supervised fine-tuning)
python run_tls_core_ablation_multiseed.py \
  --dataset-name cstnet_tls_1.3 \
  --root-path ./data/processed \
  --view-dir ./data/views/cstnet_tls_1.3 \
  --output-root ./outputs/ptt_full \
  --model-ready-cache-root ./data/ready_cache \
  --views D2 \
  --seeds 42 43 44

# Full -> NFS TopK+k PTG-D -> PTT-Distilled -> PTT-Lite end-to-end compression pipeline
python sparse_e2e_full_pipeline.py
```

Individual compression stages can also be invoked modularly via `build_distilled_ptg.py` (Algorithm 1 `TopK+k` closure) and `train_lite_joint_kd.py` (structure-aligned width transfer and flow-level logits KD).

### 3. Evaluation & CPU Latency Benchmarking

Evaluate classification performance (Accuracy, Macro-F1), effective executed-expert GFLOPs, and CPU macro-batch ($N_{\mathcal{B}}=32, P=32$) inference latency/throughput:

```bash
# Flow-level Accuracy, Macro-F1, and effective sparse GFLOPs
python eval_sparse_moe_v0.py

# CPU p50 [IQR] macro-batch latency (ms/batch) and throughput (flows/s)
python cpu_sparse_moe_benchmark.py
```

### 4. Verification Tests

Run the dataset-free unit test suite:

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
