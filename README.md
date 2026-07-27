# Sparse Protocol Tree Transformer

This repository contains the model-facing implementation of Sparse PTT. It
maps packet-level protocol fields to protocol-tree graph experts, aggregates
packet predictions at flow level, and supports the paper's compression path:

```text
Sparse PTT-Full -> NGI PTG-d -> Sparse PTT-Distilled -> Sparse PTT-Lite
```

The public code intentionally excludes plotting scripts, ablation runners,
paper tables, experiment outputs, datasets, and pretrained checkpoints.

## Environment

The project is developed with Python 3 and PyTorch. Install a PyTorch build
appropriate for your CUDA version first, then install the remaining packages:

```bash
pip install -r requirements.txt
```

For Conda users, the commands below assume an activated environment. In the
original development setup this environment is named `Pytorch_env`.

## Expected data layout

```text
data/
  categorical_vocabs/<dataset>_vocabs.yaml
  datasets_split/<dataset>/train.csv
  datasets_split/<dataset>/val.csv
  datasets_split/<dataset>/test.csv
```

Raw datasets and generated vocabularies are not distributed in this
repository. Dataset use remains subject to the terms of the corresponding
dataset provider.

## Preprocessing

Edit `configs/preprocess.yaml`, then run:

```bash
python scripts/preprocess.py --config configs/preprocess.yaml
```

The pipeline converts PCAP files to CSV, constructs flow identifiers, and
creates flow-stratified train/validation/test splits. Individual values can be
overridden without editing YAML:

```bash
python scripts/preprocess.py --config configs/preprocess.yaml \
  --set dataset_name=my_dataset --set raw_data_root=/path/to/pcaps
```

Build categorical vocabularies from the resulting training split:

```bash
python scripts/build_vocab.py \
  --train-csv data/datasets_split/my_dataset/train.csv \
  --output data/categorical_vocabs/my_dataset_vocabs.yaml
```

## Training

Edit `configs/ptt_sparse.yaml`, then run the complete Full-to-Lite pipeline:

```bash
python scripts/train.py --config configs/ptt_sparse.yaml
```

The pipeline trains Sparse PTT-Full, constructs the NGI-guided distilled
protocol tree, trains Sparse PTT-Distilled, and applies channel-projected width
compression for Sparse PTT-Lite. Existing artifacts can be supplied through
the `artifacts` section to resume or skip completed phases.

## Evaluation

Point `configs/evaluate.yaml` to a checkpoint, PTG-d specification, and dataset:

```bash
python scripts/evaluate.py --config configs/evaluate.yaml
```

Evaluation reports flow-level classification metrics and sparse-execution
statistics. Results are written below the configured run directory.

## Tests

```bash
pytest -q
```

The retained tests cover sparse dispatch semantics, effective sparse FLOPs,
configuration loading, and public CLI imports. They do not require the private
paper datasets.

## Main implementation

- `models/FieldEmbedding.py`: heterogeneous protocol-field embeddings.
- `models/ProtocolTreeGAttention_le.py`: protocol-tree GAT experts and dense MoE.
- `models/SparseProtocolTreeGAttention.py`: presence-aware grouped sparse MoE.
- `ptt/training.py`: SSL and supervised flow-level training core.
- `ptt/compression.py`: NGI PTG-d and channel-projected compression core.
- `ptt/pipeline.py`: public Sparse PTT orchestration entry point.
- `ptt/evaluation.py`: flow-level checkpoint evaluation.

## License

No license has been selected yet. Add the intended open-source license before
publishing the repository.
