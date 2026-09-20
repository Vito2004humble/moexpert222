import torch
import torch.nn as nn
import torch.nn.functional as F

class MoExpertLoss(nn.Module):
    """Combined loss for MoExpert training."""
    def __init__(self, cls_weight=1.0, balance_weight=0.1, diversity_weight=0.05, class_weights=None):
        super().__init__()
        self.cls_weight = cls_weight
        self.balance_weight = balance_weight
        self.diversity_weight = diversity_weight
        if class_weights is not None:
            self.ce = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights))
        else:
            self.ce = nn.CrossEntropyLoss()

    def diversity_loss(self, expert_outputs):
        """Encourage different experts to produce different outputs.
        -mean(pairwise cosine distance between expert outputs)
        expert_outputs: (B, n_experts, n_classes)
        """
        B, E, C = expert_outputs.shape
        # Normalize
        normed = F.normalize(expert_outputs, dim=-1)  # (B, E, C)
        # Pairwise cosine sim
        sim = torch.bmm(normed, normed.transpose(1, 2))  # (B, E, E)
        # Mask diagonal
        mask = 1.0 - torch.eye(E, device=sim.device).unsqueeze(0)
        # Mean of off-diagonal similarities
        mean_sim = (sim * mask).sum() / (B * E * (E - 1))
        return mean_sim  # Minimize similarity = maximize diversity

    def forward(self, logits, labels, gate_weights, load_balance_loss, expert_outputs):
        cls_loss = self.ce(logits, labels)
        div_loss = self.diversity_loss(expert_outputs)
        total = (self.cls_weight * cls_loss +
                 self.balance_weight * load_balance_loss +
                 self.diversity_weight * div_loss)
        return total, {
            'cls_loss': cls_loss.item(),
            'balance_loss': load_balance_loss.item() if isinstance(load_balance_loss, torch.Tensor) else load_balance_loss,
            'diversity_loss': div_loss.item(),
            'total_loss': total.item(),
        }
