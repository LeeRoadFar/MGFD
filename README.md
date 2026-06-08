# MGFD

A Multi-Granularity Fusion Distillation Framework for Semi-Supervised Active Learning in Histopathology

> This repository contains a simplified reference implementation of the core framework.
> Full implementation details, exact hyperparameters, and training configurations
> are described in the paper. For the fully reproducible version, please contact the authors.

## Dataset

Prepare CSV files with two columns: `image_path, label`. Place them under `data_csv/<dataset_name>/`:

```
data_csv/
└── <dataset_name>/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Basic training
python train.py --dataset <name> --num_class <N> --rounds 10

# With self-supervised pre-training
python train.py --dataset <name> --num_class <N> --enable_ssl_pretrain
```
