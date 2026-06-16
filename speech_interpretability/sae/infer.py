from __future__ import annotations

import numpy as np
import torch

from speech_interpretability.sae.model import SparseAutoencoder


@torch.inference_mode()
def encode_activations(model: SparseAutoencoder, activations: np.ndarray, device: str = "cpu") -> np.ndarray:
    model = model.to(device).eval()
    x = torch.as_tensor(activations, dtype=torch.float32, device=device)
    if hasattr(model, "activation_mean") and hasattr(model, "activation_std"):
        x = (x - model.activation_mean) / model.activation_std
    return model.encode(x).cpu().numpy()


@torch.inference_mode()
def reconstruct_from_codes(
    model: SparseAutoencoder, codes: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    z = torch.as_tensor(codes, dtype=torch.float32, device=device)
    x_hat = model.decode(z)
    if hasattr(model, "activation_mean") and hasattr(model, "activation_std"):
        x_hat = x_hat * model.activation_std + model.activation_mean
    return x_hat.cpu().numpy()
