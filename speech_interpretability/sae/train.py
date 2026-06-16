from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from speech_interpretability.sae.model import SparseAutoencoder, sae_loss
from speech_interpretability.utils.paths import ensure_dir
from speech_interpretability.utils.seed import seed_everything


def train_sae(
    activations: np.ndarray,
    expansion_factor: int = 4,
    sparsity_coefficient: float = 1e-3,
    lr: float = 1e-3,
    batch_size: int = 256,
    steps: int = 500,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[SparseAutoencoder, dict[str, float]]:
    seed_everything(seed)
    x = torch.as_tensor(activations, dtype=torch.float32)
    scaler_mean = x.mean(dim=0, keepdim=True)
    scaler_std = x.std(dim=0, keepdim=True).clamp_min(1e-6)
    x = (x - scaler_mean) / scaler_std

    model = SparseAutoencoder(x.shape[1], expansion_factor=expansion_factor).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True, drop_last=False)
    iterator = iter(loader)
    last = None
    for _ in range(steps):
        try:
            (batch,) = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            (batch,) = next(iterator)
        batch = batch.to(device)
        x_hat, z = model(batch)
        last = sae_loss(batch, x_hat, z, sparsity_coefficient)
        opt.zero_grad()
        last.total.backward()
        opt.step()
    assert last is not None
    model.register_buffer("activation_mean", scaler_mean.squeeze(0).to(device))
    model.register_buffer("activation_std", scaler_std.squeeze(0).to(device))
    metrics = {
        "loss": float(last.total.detach().cpu()),
        "reconstruction_loss": float(last.reconstruction.detach().cpu()),
        "l1": float(last.sparsity.detach().cpu()),
    }
    return model, metrics


def save_sae(model: SparseAutoencoder, path: str | Path, metrics: dict[str, float] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save({"state_dict": model.state_dict(), "metrics": metrics or {}, "config": {
        "input_dim": model.input_dim,
        "feature_dim": model.feature_dim,
    }}, path)
    return path
