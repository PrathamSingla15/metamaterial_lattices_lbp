"""Neural network architectures: ForwardNet and InverseNet."""

import torch
import torch.nn as nn

from pitn.config import N_BITS, N_FREQ, K_ONES, FWD_HIDDEN, FWD_DROPOUT, INV_HIDDEN, INV_DROPOUT


class MLPBlock(nn.Module):
    """Linear → BatchNorm → SiLU → Dropout."""

    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class ForwardNet(nn.Module):
    """Predicts band gap frequencies from binary lattice structure.

    Architecture: 43 → BatchNorm → [256→256→128→64] → 2
    """

    def __init__(self):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(N_BITS)

        layers = []
        in_dim = N_BITS
        for h, d in zip(FWD_HIDDEN, FWD_DROPOUT):
            layers.append(MLPBlock(in_dim, h, dropout=d))
            in_dim = h
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, N_FREQ)

    def forward(self, x):
        x = self.input_bn(x)
        x = self.hidden(x)
        return self.output(x)


class InverseNet(nn.Module):
    """Predicts binary lattice structure from target band gap frequencies.

    Architecture: 2 → [128→256→256→128] → 43 + sigmoid/top-K
    """

    def __init__(self):
        super().__init__()

        layers = []
        in_dim = N_FREQ
        for h, d in zip(INV_HIDDEN, INV_DROPOUT):
            layers.append(MLPBlock(in_dim, h, dropout=d))
            in_dim = h
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, N_BITS)

    def forward(self, x, temperature=1.0):
        """Return soft probabilities (training mode).

        Args:
            x: (B, 2) scaled frequencies
            temperature: sigmoid temperature (higher = softer)
        """
        h = self.hidden(x)
        logits = self.output(h)
        return torch.sigmoid(logits / temperature)

    @torch.no_grad()
    def predict(self, x):
        """Return hard binary vector with exactly K_ONES active edges.

        Uses top-K selection on logits for guaranteed structural validity.
        """
        self.eval()
        h = self.hidden(x)
        logits = self.output(h)
        # Select top-K positions
        _, top_idx = logits.topk(K_ONES, dim=1)
        binary = torch.zeros_like(logits)
        binary.scatter_(1, top_idx, 1.0)
        return binary
