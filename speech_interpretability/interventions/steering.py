from __future__ import annotations

import numpy as np
import pandas as pd

from speech_interpretability.sae.infer import reconstruct_from_codes
from speech_interpretability.sae.model import SparseAutoencoder


def steer_feature_codes(codes: np.ndarray, feature_id: int, alpha: float) -> np.ndarray:
    steered = codes.copy()
    scale = np.std(codes[:, feature_id]) or 1.0
    steered[:, feature_id] = np.maximum(0.0, steered[:, feature_id] + alpha * scale)
    return steered


def evaluate_feature_steering(
    sae: SparseAutoencoder,
    codes: np.ndarray,
    probe_model: object,
    feature_id: int,
    target_index: int,
    alphas: tuple[float, ...] = (-5.0, -2.0, -1.0, 1.0, 2.0, 5.0),
) -> pd.DataFrame:
    baseline_x = reconstruct_from_codes(sae, codes)
    baseline_pred = probe_model.predict(baseline_x)
    baseline_target_mean = float(baseline_pred[:, target_index].mean())
    rows = []
    for alpha in alphas:
        x_steer = reconstruct_from_codes(sae, steer_feature_codes(codes, feature_id, alpha))
        pred = probe_model.predict(x_steer)
        rows.append(
            {
                "feature_id": feature_id,
                "alpha": alpha,
                "target_mean": float(pred[:, target_index].mean()),
                "target_delta": float(pred[:, target_index].mean() - baseline_target_mean),
                "prediction_mse_from_baseline": float(np.mean((pred - baseline_pred) ** 2)),
            }
        )
    return pd.DataFrame(rows)
