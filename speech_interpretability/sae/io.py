from __future__ import annotations

from pathlib import Path

import torch

from speech_interpretability.sae.model import SparseAutoencoder


def load_sae(path: str | Path) -> SparseAutoencoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    input_dim = ckpt["config"]["input_dim"]
    feature_dim = ckpt["config"]["feature_dim"]
    model = SparseAutoencoder(input_dim, expansion_factor=feature_dim // input_dim)
    state_dict = ckpt["state_dict"]
    if "activation_mean" in state_dict and "activation_std" in state_dict:
        model.register_buffer("activation_mean", state_dict["activation_mean"].clone())
        model.register_buffer("activation_std", state_dict["activation_std"].clone())
    model.load_state_dict(state_dict)
    return model
