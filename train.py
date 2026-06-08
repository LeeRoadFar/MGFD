"""
MGFD: Multi-Granularity Feature Differentiation for Medical Image Classification.

Entry point: argument parsing and pipeline orchestration.
"""
import argparse
import datetime
import logging
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from datasets.data_loader import (
    DualAugmentWeakDataset, EvalDataset,
    DualAugmentDataset, get_loader, get_train_loader_ssl,
)
from core.trainer import seed_torch, get_files, train
from core.ssl_pretrain import self_supervised_pretrain, intelligent_initial_selection
from core.uncertainty import adaptive_uncertainty_selection


def get_arguments():
    parser = argparse.ArgumentParser(description="MGFD: Multi-Granularity Feature Differentiation")

    # Data
    parser.add_argument("--data_root", type=str, default="./data_csv",
                        help="Root directory for CSV files")
    parser.add_argument("--dataset", type=str, default="chaoyang",
                        choices=["chaoyang", "crc100k", "isic2018"],
                        help="Dataset name")
    parser.add_argument("--num_class", type=int, default=7)
    parser.add_argument("--input_size", default=150, type=int)
    parser.add_argument("--crop_size", default=150, type=int)

    # Training
    parser.add_argument("--gpu", nargs="+", type=int, default=[0])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--labeled_bs", type=int, default=26)
    parser.add_argument("--num_workers", default=12, type=int)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", default=1003, type=int)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--temperature", default=0.07, type=float)
    parser.add_argument("--momentum", default=0.99, type=float)
    parser.add_argument("--rounds", default=10, type=int)
    parser.add_argument("--query_num", type=int, default=26)

    # Early stopping
    parser.add_argument("--early_stopping", action="store_true", help="Enable early stopping")
    parser.add_argument("--patience", default=20, type=int, help="Patience for early stopping")
    parser.add_argument("--min_delta", default=0.001, type=float, help="Minimum change to qualify as improvement")

    # TensorBoard
    parser.add_argument("--log_dir", type=str, default="runs/all", help="TensorBoard log directory")

    # SSL pre-training
    parser.add_argument("--ssl_epochs", default=100, type=int, help="Self-supervised pre-training epochs")
    parser.add_argument("--ssl_lr", type=float, default=1e-3, help="SSL learning rate")
    parser.add_argument("--ssl_temperature", type=float, default=0.1, help="SSL temperature for InfoNCE")
    parser.add_argument("--enable_ssl_pretrain", action='store_true',
                        help="Enable self-supervised pre-training and intelligent initial selection")

    return parser.parse_args()


def main():
    args = get_arguments()
    seed_torch(args.seed)

    # Setup logging
    log_dir = 'runs'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'mgfd_s{args.seed}.log')

    l = logging.getLogger(__name__)
    l.setLevel(logging.INFO)
    fileHandler = logging.FileHandler(log_file, mode='a')
    l.addHandler(fileHandler)
    l.info(f'Arguments: {args}')
    l.info('MGFD: Multi-Granularity Feature Differentiation Framework')
    l.info('Innovation 1: Cross-Modal Attention Fusion + Enhanced SSL')
    l.info('Innovation 2: Self-Supervised Pre-training + Intelligent Initial Selection')
    l.info('Innovation 3: Adaptive Uncertainty-Aware Multi-Granularity Sample Selection')
    l.info(f'SSL Pre-training enabled: {args.enable_ssl_pretrain}')

    # TensorBoard
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir_tb = f"{args.log_dir}/mgfd_{current_time}_seed{args.seed}"
    writer = SummaryWriter(log_dir_tb)
    l.info(f'TensorBoard log: {log_dir_tb}')

    torch.cuda.set_device(args.gpu[0])

    # Load data
    data_dir = os.path.join(args.data_root, args.dataset)
    train_files = get_files(os.path.join(data_dir, 'train.csv'))
    np.random.shuffle(train_files)
    train_all_files = train_files.copy()
    val_files = get_files(os.path.join(data_dir, 'val.csv'))
    test_files = get_files(os.path.join(data_dir, 'test.csv'))

    val_dataset = EvalDataset(args, files=val_files)
    test_dataset = EvalDataset(args, files=test_files)
    validation_loader = get_loader(args, val_dataset)
    test_loader = get_loader(args, test_dataset)

    ssl_model = None

    # === Phase 1: Self-supervised pre-training + intelligent initial selection ===
    if args.enable_ssl_pretrain:
        ssl_model = self_supervised_pretrain(args, train_all_files, l, writer)

        initial_selected_files = intelligent_initial_selection(
            ssl_model, train_all_files, args.query_num, args, l, writer
        )
        train_files = initial_selected_files

        l.info(f"SSL initial labeled set size: {len(train_files)}")

        initial_class_dist = [0] * args.num_class
        for f in train_files:
            initial_class_dist[f['label']] += 1
        l.info(f"SSL initial class distribution: {initial_class_dist}")

        for i, count in enumerate(initial_class_dist):
            writer.add_scalar(f'SSL_Enhancement/Initial_Class_{i}_Count', count, 0)
    else:
        # Random initial selection
        train_files = train_files[:args.query_num]
        l.info(f"Random initial labeled set size: {len(train_files)}")

    train_all_ds = DualAugmentDataset(args, files=train_all_files)
    train_all_names = [f['img'] for f in train_all_files]
    train_names = [f['img'] for f in train_files]

    # === Active learning rounds ===
    for round_num in range(args.rounds):
        l.info(f"========== Round {round_num + 1}/{args.rounds} ==========")
        l.info(f"Labeled pool size: {len(train_names)}")

        # Class distribution
        train_num = [0] * args.num_class
        for name in train_names:
            label = train_all_files[train_all_names.index(name)]['label']
            train_num[label] += 1
        l.info(f'Round {round_num + 1} class distribution: {train_num}')

        if writer:
            for i, count in enumerate(train_num):
                writer.add_scalar(f'Round_{round_num+1}/Class_Distribution/Class_{i}', count, 0)

        labeled_idxs = [train_all_names.index(name) for name in train_names]
        unlabeled_idxs = [i for i, name in enumerate(train_all_names) if name not in train_names]
        train_loader = get_train_loader_ssl(args, train_all_ds, labeled_idxs, unlabeled_idxs)

        # Last two rounds: extended training
        custom_epochs = None
        if round_num >= args.rounds - 2:
            custom_epochs = 400
            l.info(f"Extended training with {custom_epochs} epochs")

        t0 = time.time()
        model1, model2 = train(train_loader, validation_loader, test_loader, l, round_num, args, custom_epochs)
        t1 = time.time()
        l.info(f"Round {round_num + 1} took {t1 - t0:.2f}s")

        if writer:
            writer.add_scalar(f'Round_{round_num+1}/Training_Time', t1 - t0, 0)

        # Sample selection for next round
        if round_num < args.rounds - 1:
            selection_names = [name for name in train_all_names if name not in train_names]
            selection_files = [f for f in train_all_files if f['img'] in selection_names]
            selection_ds = EvalDataset(args, files=selection_files)
            selection_loader = get_loader(args, ds=selection_ds)

            l.info(f"Starting adaptive uncertainty-aware sample selection...")
            q_names = adaptive_uncertainty_selection(model1, model2, selection_loader, args.query_num, round_num, args)
            l.info(f"Selected {len(q_names)} new samples")

            train_names.extend(q_names)
            train_names = list(set(train_names))

    writer.close()
    l.info("=== MGFD Complete ===")


if __name__ == '__main__':
    main()
