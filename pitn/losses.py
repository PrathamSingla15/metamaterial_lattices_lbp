"""Loss functions for forward and inverse models."""

import torch
import torch.nn.functional as F

from pitn.config import K_ONES


def forward_loss(pred, target):
    """MSE loss for forward model.

    Args:
        pred: (B, 2) predicted standardized frequencies
        target: (B, 2) true standardized frequencies
    """
    return F.mse_loss(pred, target)


def inverse_loss(p_soft, y_bits, target_freq_scaled, forward_net, lam, mu, gamma):
    """Composite loss for inverse model (4 terms, no physics).

    Args:
        p_soft: (B, 43) soft probabilities from sigmoid(logits/T)
        y_bits: (B, 43) true binary structure
        target_freq_scaled: (B, 2) target frequencies (standardized)
        forward_net: frozen ForwardNet (weights frozen, graph flows)
        lam: weight for forward verification loss
        mu: weight for cardinality penalty
        gamma: weight for entropy regularization

    Returns:
        total_loss, dict of individual loss values
    """
    # Term 1: Binary cross-entropy (per-bit reconstruction)
    L_bce = F.binary_cross_entropy(p_soft, y_bits, reduction="mean")

    # Term 2: Forward verification (round-trip frequency consistency)
    # Forward net weights are frozen but computation graph flows through p_soft
    pred_freq = forward_net(p_soft)
    L_fwd = F.mse_loss(pred_freq, target_freq_scaled)

    # Term 3: Cardinality penalty (sum of probs should equal K_ONES)
    card_sum = p_soft.sum(dim=1)  # (B,)
    L_card = ((card_sum - K_ONES) ** 2).mean()

    # Term 4: Entropy regularization (encourage decisive 0/1 outputs)
    eps = 1e-7
    p = p_soft.clamp(eps, 1 - eps)
    L_entropy = -(p * p.log() + (1 - p) * (1 - p).log()).mean()

    total = L_bce + lam * L_fwd + mu * L_card + gamma * L_entropy

    components = {
        "L_bce": L_bce.item(),
        "L_fwd": L_fwd.item(),
        "L_card": L_card.item(),
        "L_entropy": L_entropy.item(),
        "total": total.item(),
    }
    return total, components
