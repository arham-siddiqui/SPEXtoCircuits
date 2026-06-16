from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def pearsonr_per_dim(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = []
    for dim in range(y_true.shape[1]):
        a = y_true[:, dim]
        b = y_pred[:, dim]
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            out.append(0.0)
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.asarray(out)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    corr = pearsonr_per_dim(y_true, y_pred)
    return {
        "pearson_mean": float(np.mean(corr)),
        "pearson_max": float(np.max(corr)),
        "r2": float(r2_score(y_true, y_pred, multioutput="variance_weighted")),
        "mse": float(mean_squared_error(y_true, y_pred)),
    }
