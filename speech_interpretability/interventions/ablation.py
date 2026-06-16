from __future__ import annotations

import numpy as np
import pandas as pd

from speech_interpretability.evals.metrics import regression_metrics
from speech_interpretability.sae.infer import reconstruct_from_codes
from speech_interpretability.sae.model import SparseAutoencoder


def ablate_feature_codes(codes: np.ndarray, feature_id: int) -> np.ndarray:
    ablated = codes.copy()
    ablated[:, feature_id] = 0.0
    return ablated


def evaluate_feature_ablation(
    sae: SparseAutoencoder,
    codes: np.ndarray,
    probe_model: object,
    targets: np.ndarray,
    feature_id: int,
    random_feature_ids: list[int] | None = None,
) -> pd.DataFrame:
    baseline_x = reconstruct_from_codes(sae, codes)
    baseline_pred = probe_model.predict(baseline_x)
    baseline = regression_metrics(targets, baseline_pred)

    rows = []
    for label, fid in [("selected", feature_id)] + [
        ("random", rid) for rid in (random_feature_ids or [])
    ]:
        x_ablate = reconstruct_from_codes(sae, ablate_feature_codes(codes, fid))
        pred = probe_model.predict(x_ablate)
        metrics = regression_metrics(targets, pred)
        rows.append(
            {
                "feature_id": fid,
                "condition": label,
                "pearson_mean": metrics["pearson_mean"],
                "pearson_drop": baseline["pearson_mean"] - metrics["pearson_mean"],
                "mse_delta": metrics["mse"] - baseline["mse"],
            }
        )
    return pd.DataFrame(rows)
