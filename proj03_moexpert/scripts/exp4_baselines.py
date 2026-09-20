#!/usr/bin/env python3
"""Experiment 4: Baseline comparison on HAR using 5-fold CV."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import json
import time
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from src.models.baselines import (extract_features, get_svm_baseline, get_rf_baseline,
                                   CNN1D, BiLSTMClassifier, SingleMLP, DenseMoE, SwitchTop1)
from src.data.split import create_all_splits, get_fold_masks
from src.train.train import train_moexpert

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'

def eval_metrics(y_true, y_pred, y_prob=None):
    n_classes = len(np.unique(y_true))
    metrics = {
        'acc': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    if y_prob is not None and n_classes > 2:
        try:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            if y_prob.shape[1] >= n_classes:
                metrics['auc'] = roc_auc_score(y_bin, y_prob[:, :n_classes], average='macro', multi_class='ovr')
            else:
                metrics['auc'] = 0.5
        except Exception:
            metrics['auc'] = 0.5
    else:
        metrics['auc'] = 0.5
    return metrics

def train_dl_baseline(model_class, X_train, y_train, X_test, y_test, device, **kwargs):
    """Train a DL baseline model with same training loop."""
    n_classes = len(np.unique(np.concatenate([y_train, y_test])))
    in_channels = X_train.shape[1]
    model = model_class(in_channels=in_channels, n_classes=n_classes, **kwargs).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = torch.nn.CrossEntropyLoss()
    
    train_ds = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train), torch.LongTensor(y_train))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True)
    
    best_f1 = 0
    patience_counter = 0
    
    for epoch in range(60):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        
        # Validate
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test).to(device)
            logits = model(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
        
        m = eval_metrics(y_test, preds, probs)
        if m['f1_macro'] > best_f1:
            best_f1 = m['f1_macro']
            best_metrics = m
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 12:
                break
    
    return best_metrics

def run_exp4():
    print("=" * 60)
    print("Experiment 4: Baseline Comparison")
    print("=" * 60)
    
    data = np.load(PROC / 'har.npz')
    X, y, subjects = data['windows'], data['labels'], data['subjects']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    folds = create_all_splits(subjects, n_folds=5, seed=42)
    
    methods = {
        'SVM-RBF': 'ml',
        'Random Forest': 'ml',
        'CNN-1D': 'dl',
        'BiLSTM': 'dl',
        'SingleMLP': 'dl',
        'DenseMoE': 'dl',
        'SwitchTop1': 'dl',
        'MoExpert': 'moexpert',
    }
    
    all_results = {m: [] for m in methods}
    
    for fold_i, (train_subj, test_subj) in enumerate(folds):
        print(f"\n--- Fold {fold_i+1}/5 ---")
        train_mask, test_mask = get_fold_masks(subjects, train_subj, test_subj)
        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask], y[test_mask]
        
        # Transpose for feature extraction: (N, C, T) -> (N, T, C)
        X_tr_feat = X_tr.transpose(0, 2, 1)
        X_te_feat = X_te.transpose(0, 2, 1)
        
        for method_name, method_type in methods.items():
            t0 = time.time()
            
            if method_name == 'SVM-RBF':
                feats_tr = extract_features(X_tr_feat)
                feats_te = extract_features(X_te_feat)
                clf = get_svm_baseline()
                clf.fit(feats_tr, y_tr)
                preds = clf.predict(feats_te)
                probs = clf.predict_proba(feats_te)
                m = eval_metrics(y_te, preds, probs)
                
            elif method_name == 'Random Forest':
                feats_tr = extract_features(X_tr_feat)
                feats_te = extract_features(X_te_feat)
                clf = get_rf_baseline()
                clf.fit(feats_tr, y_tr)
                preds = clf.predict(feats_te)
                probs = clf.predict_proba(feats_te)
                m = eval_metrics(y_te, preds, probs)
                
            elif method_name == 'CNN-1D':
                m = train_dl_baseline(CNN1D, X_tr, y_tr, X_te, y_te, device)
            elif method_name == 'BiLSTM':
                m = train_dl_baseline(BiLSTMClassifier, X_tr, y_tr, X_te, y_te, device)
            elif method_name == 'SingleMLP':
                m = train_dl_baseline(SingleMLP, X_tr, y_tr, X_te, y_te, device)
            elif method_name == 'DenseMoE':
                m = train_dl_baseline(DenseMoE, X_tr, y_tr, X_te, y_te, device)
            elif method_name == 'SwitchTop1':
                m = train_dl_baseline(SwitchTop1, X_tr, y_tr, X_te, y_te, device)
            elif method_name == 'MoExpert':
                _, metrics, _ = train_moexpert(X_tr, y_tr, X_te, y_te,
                    config={'epochs': 60, 'patience': 12, 'batch_size': 128},
                    device=device)
                m = {'acc': metrics['acc'], 'f1_macro': metrics['f1_macro'],
                     'f1_weighted': metrics['f1_weighted'], 'auc': metrics['auc']}
            
            elapsed = time.time() - t0
            m['time'] = elapsed
            all_results[method_name].append(m)
            print(f"  {method_name:15s}: Acc={m['acc']:.4f} F1={m['f1_macro']:.4f} AUC={m.get('auc',0):.4f} ({elapsed:.1f}s)")
    
    # Aggregate results
    rows = []
    for method_name in methods:
        results = all_results[method_name]
        row = {'Method': method_name}
        for metric in ['acc', 'f1_macro', 'f1_weighted', 'auc']:
            vals = [r[metric] for r in results]
            row[f'{metric}_mean'] = np.mean(vals)
            row[f'{metric}_std'] = np.std(vals)
        rows.append(row)
    
    df = pd.DataFrame(rows)
    save_path = RESULTS / 'tables' / 'exp4_baselines.csv'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    
    print(f"\n{'='*60}")
    print("Baseline Comparison Results:")
    print(df.to_string(index=False))
    print(f"\nSaved to {save_path}")
    
    with open(RESULTS / 'tables' / 'exp4_full_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

if __name__ == '__main__':
    run_exp4()
