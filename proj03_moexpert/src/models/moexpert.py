import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SharedBackbone(nn.Module):
    """Shallow shared CNN for low-level feature extraction."""
    def __init__(self, in_channels=6, hidden=64, out_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, out_dim, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(0.15)
        self.gap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x: (B, C, T)
        x = self.drop(F.gelu(self.bn1(self.conv1(x))))
        x = self.drop(F.gelu(self.bn2(self.conv2(x))))
        x = self.gap(x).squeeze(-1)  # (B, out_dim)
        return x


class ExpertNetwork(nn.Module):
    """Single expert: independent 2-layer MLP."""
    def __init__(self, in_dim=128, hidden=64, n_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, h):
        return self.net(h)


class SparseGatingNetwork(nn.Module):
    """Sparse Top-k gating network with load balancing."""
    def __init__(self, in_dim=128, n_experts=6, top_k=2, noise_std=0.1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, n_experts),
        )

    def forward(self, h):
        logits = self.gate(h)  # (B, n_experts)

        # Add noise during training for load balancing
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        # Top-k sparse gating
        top_k_vals, top_k_idx = torch.topk(logits, self.top_k, dim=-1)

        # Create sparse mask
        mask = torch.zeros_like(logits).scatter_(1, top_k_idx, 1.0)

        # Softmax only on top-k positions
        masked_logits = logits.masked_fill(mask == 0, float('-inf'))
        gate_weights = F.softmax(masked_logits, dim=-1)  # (B, n_experts)

        # Load balancing loss
        # f_i: fraction of tokens dispatched to expert i
        f = mask.mean(dim=0)  # (n_experts,)
        # P_i: mean gate probability for expert i (before sparsification)
        P = F.softmax(logits, dim=-1).mean(dim=0)  # (n_experts,)
        load_balance_loss = self.n_experts * (f * P).sum()

        return gate_weights, load_balance_loss


class MoExpert(nn.Module):
    """Mixture-of-Experts Gait Recognition with Gate-Guided Impedance Interpolation."""
    def __init__(self, in_channels=6, n_classes=6, n_experts=6,
                 backbone_dim=128, expert_hidden=64, top_k=2,
                 gate_noise=0.1):
        super().__init__()
        self.n_classes = n_classes
        self.n_experts = n_experts

        self.backbone = SharedBackbone(in_channels, 64, backbone_dim)
        self.experts = nn.ModuleList([
            ExpertNetwork(backbone_dim, expert_hidden, n_classes)
            for _ in range(n_experts)
        ])
        self.gating = SparseGatingNetwork(backbone_dim, n_experts, top_k, gate_noise)

    def forward(self, x):
        """
        Input: x in (B, C, T), e.g. (B, 6, 128)
        Output:
          logits: (B, n_classes)
          gate_weights: (B, n_experts)
          load_balance_loss: scalar
          expert_outputs: (B, n_experts, n_classes)
        """
        h = self.backbone(x)  # (B, backbone_dim)
        gate_weights, lb_loss = self.gating(h)  # (B, n_experts), scalar

        expert_outs = torch.stack([
            expert(h) for expert in self.experts
        ], dim=1)  # (B, n_experts, n_classes)

        # Weighted fusion
        logits = torch.einsum('be,bec->bc', gate_weights, expert_outs)

        return logits, gate_weights, lb_loss, expert_outs

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_expert_stats(self, gate_weights):
        """Compute expert utilization statistics."""
        # gate_weights: (B, n_experts)
        active = (gate_weights > 0).float()
        utilization = active.mean(dim=0)  # fraction of samples using each expert
        avg_weight = gate_weights.mean(dim=0)  # average weight per expert
        return {
            'utilization': utilization.detach().cpu().numpy(),
            'avg_weight': avg_weight.detach().cpu().numpy(),
        }
