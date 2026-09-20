#!/usr/bin/env python3
"""Experiment 1: Main classification on HAR 5-fold CV."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import json
import pandas as pd
from pathlib import Path
from src.train.train import train_moexpert, create_dataloader, evaluate
from src.train.losses import MoExpertLoss
from src.data.split import create_all_splits, get_fold_masks

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'

def run_exp1():
    print("=" * 60)
    print("Experiment 1: HAR 5-fold Subject-level CV")
    print("=" * 60)

    data = np.load(PROC / 'har.npz')
    X, y, subjects = data['windows'], data['labels'], data['subjects']
    print(f"Data: X={X.shape}, y={y.shape}, subjects={np.unique(subjects)}")

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    folds = create_all_splits(subjects, n_folds=5, seed=42)
    all_results = []

    for fold_i, (train_subj, test_subj) in enumerate(folds):
        print(f"\n--- Fold {fold_i+1}/5 ---")
        print(f"  Train subjects: {train_subj}")
        print(f"  Test subjects: {test_subj}")

        train_mask, test_mask = get_fold_masks(subjects, train_subj, test_subj)
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

        save_dir = RESULTS / 'checkpoints' / f'exp1_fold{fold_i}'
        model, metrics, history = train_moexpert(
            X_train, y_train, X_test, y_test,
            config={'epochs': 60, 'patience': 12, 'batch_size': 128},
            device=device, save_dir=str(save_dir)
        )

        fold_res = {
            'fold': fold_i,
            'train_subjects': train_subj.tolist() if hasattr(train_subj, 'tolist') else list(train_subj),
            'test_subjects': test_subj.tolist() if hasattr(test_subj, 'tolist') else list(test_subj),
            'acc': metrics['acc'],
            'f1_macro': metrics['f1_macro'],
            'f1_weighted': metrics['f1_weighted'],
            'auc': metrics['auc'],
            'per_class_f1': metrics['per_class_f1'],
            'confusion_matrix': metrics['confusion_matrix'],
        }
        all_results.append(fold_res)
        print(f"  Results: Acc={metrics['acc']:.4f}, F1={metrics['f1_macro']:.4f}, AUC={metrics['auc']:.4f}")

    # Summary
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ['confusion_matrix', 'per_class_f1', 'train_subjects', 'test_subjects']} for r in all_results])
    mean_row = df.mean(numeric_only=True).to_dict()
    mean_row['fold'] = 'mean'
    std_row = df.std(numeric_only=True).to_dict()
    std_row['fold'] = 'std'
    df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)

    save_path = RESULTS / 'tables' / 'exp1_main_results.csv'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"\n{'='*60}")
    print(f"Summary saved to {save_path}")
    print(df.to_string(index=False))

    with open(RESULTS / 'tables' / 'exp1_full_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    return all_results

if __name__ == '__main__':
    run_exp1()
