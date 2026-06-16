from __future__ import annotations

import numpy as np
import pandas as pd


def feature_target_correlations(
    codes: np.ndarray, targets: np.ndarray, target_names: list[str] | None = None
) -> pd.DataFrame:
    if targets.ndim == 1:
        targets = targets[:, None]
    target_names = target_names or [f"target_{idx}" for idx in range(targets.shape[1])]
    rows = []
    for feature_id in range(codes.shape[1]):
        feature = codes[:, feature_id]
        freq = float((feature > 1e-6).mean())
        if np.std(feature) < 1e-8:
            continue
        for target_idx, target_name in enumerate(target_names):
            target = targets[:, target_idx]
            if np.std(target) < 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(feature, target)[0, 1])
            rows.append(
                {
                    "feature_id": feature_id,
                    "target": target_name,
                    "correlation": corr,
                    "abs_correlation": abs(corr),
                    "activation_frequency": freq,
                }
            )
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def top_activating_frames(codes: np.ndarray, feature_id: int, top_k: int = 10) -> pd.DataFrame:
    values = codes[:, feature_id]
    indices = np.argsort(values)[::-1][:top_k]
    return pd.DataFrame({"frame": indices, "activation": values[indices]})
