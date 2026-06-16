from __future__ import annotations

import numpy as np


def sae_activation_metrics(codes: np.ndarray, threshold: float = 1e-6) -> dict[str, float]:
    active = codes > threshold
    return {
        "average_l0": float(active.sum(axis=1).mean()),
        "activation_frequency_mean": float(active.mean(axis=0).mean()),
        "dead_feature_rate": float((active.mean(axis=0) == 0).mean()),
    }
