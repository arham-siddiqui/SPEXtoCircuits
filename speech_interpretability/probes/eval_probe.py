from __future__ import annotations

import pandas as pd

from speech_interpretability.probes.ridge_probe import ProbeResult


def probe_results_to_frame(results: list[ProbeResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append({"layer": result.layer, **result.metrics})
    return pd.DataFrame(rows).sort_values("layer")


def best_layer(results: list[ProbeResult], metric: str = "pearson_mean") -> int:
    return max(results, key=lambda result: result.metrics[metric]).layer
