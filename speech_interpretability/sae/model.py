from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class SAELoss:
    total: torch.Tensor
    reconstruction: torch.Tensor
    sparsity: torch.Tensor


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, expansion_factor: int = 4):
        super().__init__()
        feature_dim = input_dim * expansion_factor
        self.encoder = nn.Linear(input_dim, feature_dim)
        self.decoder = nn.Linear(feature_dim, input_dim)
        self.feature_dim = feature_dim
        self.input_dim = input_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def sae_loss(
    x: torch.Tensor, x_hat: torch.Tensor, z: torch.Tensor, sparsity_coefficient: float
) -> SAELoss:
    reconstruction = F.mse_loss(x_hat, x)
    sparsity = z.abs().mean()
    total = reconstruction + sparsity_coefficient * sparsity
    return SAELoss(total, reconstruction, sparsity)
