#!/usr/bin/env python3
"""Experiment 2: Gate weight analysis."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import json
import pandas as pd
from pathlib import Path
from src.models.moexpert import MoExpert
from src.data.split import create_all_splits, get_fold_masks
from src.models.impedance_controller import ImpedanceInterpolator
from src.data.label_mapper import LABEL_NAMES

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'

def run_exp2():
    print("=" * 60)
    print("Experiment 2: Gate Weight Analysis")
    print("=" * 60)

    data = np.load(PROC / 'har.npz')
    X, y, subjects = data['windows'], data['labels'], data['subjects']
    print(f"Data: X={X.shape}, y={y.shape}")

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Train one model on first fold
    folds = create_all_splits(subjects, 5, 42)
    train_subj, test_subj = folds[0]
    train_mask, test_mask = get_fold_masks(subjects, train_subj, test_subj)
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    from src.train.train import train_moexpert
    model, metrics, _ = train_moexpert(X_train, y_train, X_test, y_test,
                                        config={'epochs': 40, 'patience': 10},
                                        device=device)

    # Get gate weights for test set
    model.eval()
    X_t = torch.FloatTensor(X_test).permute(0, 2, 1).to(device)
    with torch.no_grad():
        logits, gate_weights, _, expert_outs = model(X_t)
    preds = logits.argmax(1).cpu().numpy()
    gate_np = gate_weights.cpu().numpy()

    # Per-class gate analysis
    gate_per_class = {}
    for c in range(6):
        mask = y_test == c
        if mask.sum() > 0:
            gate_per_class[LABEL_NAMES[c]] = gate_np[mask].mean(axis=0).tolist()

    print("\nGate weights per class (avg):")
    for cls, weights in gate_per_class.items():
        top_experts = np.argsort(weights)[::-1][:2]
        print(f"  {cls:20s}: top experts={top_experts}, weights={[f'{w:.3f}' for w in weights]}")

    # Gate smoothness analysis
    # Compute consecutive frame gate similarity
    gate_smooth = []
    for i in range(1, len(gate_np)):
        sim = np.dot(gate_np[i], gate_np[i-1]) / (np.linalg.norm(gate_np[i]) * np.linalg.norm(gate_np[i-1]) + 1e-8)
        gate_smooth.append(sim)
    smoothness = np.mean(gate_smooth)
    hard_smoothness = 1.0
    print(f"\nGate weight smoothness: {smoothness:.4f} (hard switch: {hard_smoothness:.4f})")

    # Expert specialization (diversity)
    expert_diversity = 0.0
    n_experts = gate_np.shape[1]
    for i in range(n_experts):
        for j in range(i+1, n_experts):
            cos_sim = np.mean([np.dot(gate_np[k, :], gate_np[k, :]) for k in range(len(gate_np))])
            expert_diversity += 1 - cos_sim
    expert_diversity /= max(1, n_experts * (n_experts - 1) / 2)

    results = {
        'gate_per_class': gate_per_class,
        'smoothness': float(smoothness),
        'expert_diversity': float(expert_diversity),
        'test_acc': float(metrics['acc']),
        'test_f1': float(metrics['f1_macro']),
    }

    save_path = RESULTS / 'tables'
    save_path.mkdir(parents=True, exist_ok=True)
    with open(save_path / 'exp2_gate_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save gate weights for visualization
    np.savez_compressed(RESULTS / 'data' / 'exp2_gate_weights.npz',
                        gate_weights=gate_np, y_true=y_test, y_pred=preds)
    (RESULTS / 'data').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / 'data' / 'exp2_gate_weights.npz',
                        gate_weights=gate_np, y_true=y_test, y_pred=preds)

    print(f"\nResults saved to {save_path / 'exp2_gate_analysis.json'}")
    return results

if __name__ == '__main__':
    run_exp2()
