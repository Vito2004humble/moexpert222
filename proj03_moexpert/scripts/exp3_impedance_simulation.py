#!/usr/bin/env python3
"""Experiment 3: Impedance controller simulation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import json
from pathlib import Path
from src.models.moexpert import MoExpert
from src.models.impedance_controller import ImpedanceInterpolator
from src.data.split import create_all_splits, get_fold_masks
from src.train.train import train_moexpert

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'

def run_exp3():
    print("=" * 60)
    print("Experiment 3: Impedance Controller Simulation")
    print("=" * 60)

    data = np.load(PROC / 'har.npz')
    X, y, subjects = data['windows'], data['labels'], data['subjects']

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Train model
    folds = create_all_splits(subjects, 5, 42)
    train_subj, test_subj = folds[0]
    train_mask, test_mask = get_fold_masks(subjects, train_subj, test_subj)
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    model, metrics, _ = train_moexpert(X_train, y_train, X_test, y_test,
                                        config={'epochs': 40, 'patience': 10}, device=device)

    # Get gate weights
    model.eval()
    X_t = torch.FloatTensor(X_test).permute(0,2,1).to(device)
    with torch.no_grad():
        logits, gate_weights, _, _ = model(X_t)

    gate_np = gate_weights.cpu().numpy()

    # Impedance simulation
    interp = ImpedanceInterpolator()
    K_moe, D_moe, _ = interp.interpolate(gate_np)
    K_hard, D_hard = interp.hard_switch_impedance(y_test)

    # Jerk analysis
    jerk_K_moe = interp.jerk_metric(K_moe)
    jerk_D_moe = interp.jerk_metric(D_moe)
    jerk_K_hard = interp.jerk_metric(K_hard)
    jerk_D_hard = interp.jerk_metric(D_hard)

    print(f"\nK Jerk: MoE={jerk_K_moe:.4f}, Hard={jerk_K_hard:.4f}, Ratio={jerk_K_moe/(jerk_K_hard+1e-8):.4f}")
    print(f"D Jerk: MoE={jerk_D_moe:.4f}, Hard={jerk_D_hard:.4f}, Ratio={jerk_D_moe/(jerk_D_hard+1e-8):.4f}")

    # Torque simulation
    t = np.linspace(0, 2.56, len(K_moe))
    q = 0.5 * np.sin(2 * np.pi * t)
    q_dot = np.gradient(q, t)
    tau_moe = K_moe * (-q) + D_moe * (-q_dot)
    tau_hard = K_hard * (-q) + D_hard * (-q_dot)

    jerk_tau_moe = interp.jerk_metric(tau_moe)
    jerk_tau_hard = interp.jerk_metric(tau_hard)

    dtau_moe = np.diff(tau_moe)
    dtau_hard = np.diff(tau_hard)
    energy_moe = np.sum(dtau_moe**2)
    energy_hard = np.sum(dtau_hard**2)

    results = {
        'K_jerk_moe': float(jerk_K_moe), 'K_jerk_hard': float(jerk_K_hard),
        'K_jerk_ratio': float(jerk_K_moe/(jerk_K_hard+1e-8)),
        'D_jerk_moe': float(jerk_D_moe), 'D_jerk_hard': float(jerk_D_hard),
        'D_jerk_ratio': float(jerk_D_moe/(jerk_D_hard+1e-8)),
        'tau_jerk_moe': float(jerk_tau_moe), 'tau_jerk_hard': float(jerk_tau_hard),
        'tau_jerk_ratio': float(jerk_tau_moe/(jerk_tau_hard+1e-8)),
        'transition_energy_moe': float(energy_moe), 'transition_energy_hard': float(energy_hard),
        'energy_ratio': float(energy_moe/(energy_hard+1e-8)),
        'test_acc': float(metrics['acc']), 'test_f1': float(metrics['f1_macro']),
    }

    save_dir = RESULTS / 'tables'
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / 'exp3_impedance.json', 'w') as f:
        json.dump(results, f, indent=2)

    data_dir = RESULTS / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / 'exp3_impedance_data.npz',
                        K_moe=K_moe, K_hard=K_hard, D_moe=D_moe, D_hard=D_hard,
                        tau_moe=tau_moe, tau_hard=tau_hard, t=t, q=q, gate_weights=gate_np)

    print(f"\nTransition Energy: MoE={energy_moe:.2f}, Hard={energy_hard:.2f}, Ratio={energy_moe/(energy_hard+1e-8):.4f}")
    print(f"Results saved to {save_dir / 'exp3_impedance.json'}")
    return results

if __name__ == '__main__':
    run_exp3()
