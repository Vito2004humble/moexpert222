import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ===== Hand-crafted Feature Extraction =====
def extract_features(X):
    """Extract statistical features from windowed data.
    X: (N, T, C) -> features: (N, 8*C)
    """
    features = []
    for i in range(X.shape[0]):
        window = X[i]  # (T, C)
        f = []
        for ch in range(window.shape[1]):
            sig = window[:, ch]
            f.extend([
                np.mean(sig), np.std(sig), np.max(sig), np.min(sig),
                np.max(sig) - np.min(sig),  # peak-to-peak
                np.sum(np.diff(np.sign(sig)) != 0),  # zero crossings
                np.sqrt(np.mean(sig**2)),  # RMS
                -np.sum(np.abs(np.fft.fft(sig)[:len(sig)//2])**2 *
                        np.log(np.abs(np.fft.fft(sig)[:len(sig)//2])**2 + 1e-12)) / len(sig),  # spectral entropy approx
            ])
        features.append(f)
    return np.array(features)

def get_svm_baseline():
    return Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', C=10, gamma='scale', probability=True))])

def get_rf_baseline():
    return Pipeline([('scaler', StandardScaler()), ('rf', RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))])

# ===== Deep Learning Baselines =====
class CNN1D(nn.Module):
    """4-layer 1D CNN baseline."""
    def __init__(self, in_channels=6, n_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, x):
        h = self.features(x).squeeze(-1)
        return self.classifier(h)


class BiLSTMClassifier(nn.Module):
    """2-layer BiLSTM baseline."""
    def __init__(self, in_channels=6, n_classes=6, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.classifier = nn.Sequential(nn.Linear(hidden*2, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, x):
        # x: (B, C, T) -> (B, T, C)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        h = out[:, -1, :]  # last timestep
        return self.classifier(h)


class SingleMLP(nn.Module):
    """Single MLP with same parameter count as MoExpert (ablation control)."""
    def __init__(self, in_channels=6, n_classes=6, backbone_dim=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.15),
            nn.AdaptiveAvgPool1d(1),
        )
        # Larger MLP to match MoExpert params
        self.classifier = nn.Sequential(
            nn.Linear(backbone_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        h = self.backbone(x).squeeze(-1)
        return self.classifier(h)


class DenseMoE(nn.Module):
    """Dense MoE (no Top-k sparsification) - all experts always active."""
    def __init__(self, in_channels=6, n_classes=6, n_experts=6, backbone_dim=128, expert_hidden=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(64, backbone_dim, 3, padding=1), nn.BatchNorm1d(backbone_dim), nn.GELU(), nn.Dropout(0.15),
            nn.AdaptiveAvgPool1d(1),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(backbone_dim, expert_hidden), nn.BatchNorm1d(expert_hidden),
                          nn.GELU(), nn.Dropout(0.2), nn.Linear(expert_hidden, n_classes))
            for _ in range(n_experts)
        ])
        self.gate = nn.Sequential(nn.Linear(backbone_dim, 64), nn.GELU(), nn.Linear(64, n_experts), nn.Softmax(dim=-1))

    def forward(self, x):
        h = self.backbone(x).squeeze(-1)
        gate_w = self.gate(h)  # (B, n_experts) dense
        expert_outs = torch.stack([e(h) for e in self.experts], dim=1)
        logits = torch.einsum('be,bec->bc', gate_w, expert_outs)
        return logits


class SwitchTop1(nn.Module):
    """Switch Transformer style Top-1 gating."""
    def __init__(self, in_channels=6, n_classes=6, n_experts=6, backbone_dim=128, expert_hidden=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(64, backbone_dim, 3, padding=1), nn.BatchNorm1d(backbone_dim), nn.GELU(), nn.Dropout(0.15),
            nn.AdaptiveAvgPool1d(1),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(backbone_dim, expert_hidden), nn.BatchNorm1d(expert_hidden),
                          nn.GELU(), nn.Dropout(0.2), nn.Linear(expert_hidden, n_classes))
            for _ in range(n_experts)
        ])
        self.gate = nn.Sequential(nn.Linear(backbone_dim, 64), nn.GELU(), nn.Linear(64, n_experts))

    def forward(self, x):
        h = self.backbone(x).squeeze(-1)
        logits_gate = self.gate(h)
        top1_idx = logits_gate.argmax(dim=-1, keepdim=True)
        mask = torch.zeros_like(logits_gate).scatter_(1, top1_idx, 1.0)
        gate_w = F.softmax(logits_gate.masked_fill(mask == 0, float('-inf')), dim=-1)
        expert_outs = torch.stack([e(h) for e in self.experts], dim=1)
        logits = torch.einsum('be,bec->bc', gate_w, expert_outs)
        return logits
