from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from speech_interpretability.evals.metrics import regression_metrics


@dataclass
class ProbeResult:
    layer: int
    metrics: dict[str, float]
    model: object
    y_test: np.ndarray
    y_pred: np.ndarray


class TargetScaledRegressor:
    def __init__(self, model: Pipeline, target_scaler: StandardScaler):
        self.model = model
        self.target_scaler = target_scaler

    def predict(self, x: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
            pred = self.target_scaler.inverse_transform(self.model.predict(x))
        if not np.isfinite(pred).all():
            raise FloatingPointError("Probe produced non-finite predictions.")
        return pred


def train_ridge_probe(
    x: np.ndarray,
    y: np.ndarray,
    layer: int,
    alphas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    test_size: float = 0.25,
    seed: int = 0,
) -> ProbeResult:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, shuffle=True
    )
    model = Pipeline(
        [
            ("x_scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=list(alphas))),
        ]
    )
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
        model.fit(x_train, y_train_scaled)
    wrapped = TargetScaledRegressor(model, y_scaler)
    y_pred = wrapped.predict(x_test)
    return ProbeResult(layer, regression_metrics(y_test, y_pred), wrapped, y_test, y_pred)


def run_layerwise_ridge(
    activations: dict[int, np.ndarray], targets: np.ndarray, seed: int = 0
) -> list[ProbeResult]:
    return [
        train_ridge_probe(activations[layer], targets, layer=layer, seed=seed)
        for layer in sorted(activations)
    ]
