import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import torch.nn as nn
import numpy as np
import json
import time
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, confusion_matrix
from src.models.moexpert import MoExpert
from src.train.losses import MoExpertLoss

def create_dataloader(X, y, batch_size=128, shuffle=True):
    X_t = torch.FloatTensor(X).permute(0, 2, 1)  # (N, C, T)
    y_t = torch.LongTensor(y)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True)

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, grad_clip=1.0):
    model.train()
    total_loss, total_samples = 0, 0
    all_preds, all_labels = [], []
    all_gate_weights = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=scaler is not None):
            logits, gate_w, lb_loss, expert_outs = model(X_batch)
            loss, loss_dict = criterion(logits, y_batch, gate_w, lb_loss, expert_outs)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * len(y_batch)
        total_samples += len(y_batch)
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())
        all_gate_weights.append(gate_w.detach().cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    gate_w_all = np.concatenate(all_gate_weights)

    return {
        'loss': total_loss / total_samples,
        'acc': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        'gate_utilization': (gate_w_all > 0).mean(axis=0).tolist(),
    }

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_samples = 0, 0
    all_preds, all_labels, all_probs = [], [], []
    all_gate_weights = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits, gate_w, lb_loss, expert_outs = model(X_batch)
        loss, _ = criterion(logits, y_batch, gate_w, lb_loss, expert_outs)

        total_loss += loss.item() * len(y_batch)
        total_samples += len(y_batch)
        probs = torch.softmax(logits, dim=-1)
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_gate_weights.append(gate_w.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    gate_w_all = np.concatenate(all_gate_weights)

    n_classes = probs.shape[1]
    try:
        from sklearn.preprocessing import label_binarize
        y_bin = label_binarize(labels, classes=list(range(n_classes)))
        auc = roc_auc_score(y_bin, probs, average='macro', multi_class='ovr')
    except:
        auc = 0.0

    return {
        'loss': total_loss / total_samples,
        'acc': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=0),
        'auc': auc,
        'confusion_matrix': confusion_matrix(labels, preds).tolist(),
        'gate_weights': gate_w_all,
        'predictions': preds,
        'labels': labels,
        'probabilities': probs,
        'gate_utilization': (gate_w_all > 0).mean(axis=0).tolist(),
        'per_class_f1': f1_score(labels, preds, average=None, zero_division=0).tolist(),
    }


def train_moexpert(X_train, y_train, X_val, y_val, config=None, device='cuda', save_dir=None):
    """Full training loop for MoExpert."""
    if config is None:
        config = {}

    # Defaults
    n_classes = len(np.unique(np.concatenate([y_train, y_val])))
    in_channels = X_train.shape[2] if X_train.ndim == 3 else X_train.shape[1]
    lr = config.get('lr', 5e-4)
    wd = config.get('weight_decay', 1e-4)
    epochs = config.get('epochs', 60)
    batch_size = config.get('batch_size', 128)
    patience = config.get('patience', 12)
    n_experts = config.get('n_experts', 6)
    top_k = config.get('top_k', 2)
    gate_noise = config.get('gate_noise', 0.1)
    balance_weight = config.get('balance_weight', 0.1)
    diversity_weight = config.get('diversity_weight', 0.05)

    # Create data loaders
    train_loader = create_dataloader(X_train, y_train, batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, batch_size, shuffle=False)

    # Model
    model = MoExpert(
        in_channels=in_channels, n_classes=n_classes, n_experts=n_experts,
        backbone_dim=128, expert_hidden=64, top_k=top_k, gate_noise=gate_noise
    ).to(device)
    print(f"  MoExpert: {model.count_parameters():,} parameters, {n_experts} experts, top-{top_k}")

    # Loss, optimizer, scheduler
    criterion = MoExpertLoss(balance_weight=balance_weight, diversity_weight=diversity_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda') if device == 'cuda' and torch.cuda.is_available() else None

    # Training loop
    best_f1 = 0
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(epochs):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history.append({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_acc': train_metrics['acc'],
            'val_loss': val_metrics['loss'],
            'val_acc': val_metrics['acc'],
            'val_f1_macro': val_metrics['f1_macro'],
            'val_auc': val_metrics['auc'],
            'lr': optimizer.param_groups[0]['lr'],
        })

        if val_metrics['f1_macro'] > best_f1:
            best_f1 = val_metrics['f1_macro']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: loss={train_metrics['loss']:.4f} acc={train_metrics['acc']:.3f} | "
                  f"Val: loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.3f} "
                  f"F1={val_metrics['f1_macro']:.3f} AUC={val_metrics['auc']:.3f} | "
                  f"{elapsed:.1f}s")

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Load best model
    model.load_state_dict(best_state)
    model.to(device)

    # Final evaluation
    final = evaluate(model, val_loader, criterion, device)

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_dir / 'best_model.pt')
        with open(save_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)
        with open(save_dir / 'final_metrics.json', 'w') as f:
            json.dump({k: v for k, v in final.items()
                       if k not in ['gate_weights', 'predictions', 'labels', 'probabilities']}, f, indent=2)

    return model, final, history
