from __future__ import annotations

import pandas as pd


def build_feature_graph_table(
    ranking: pd.DataFrame, ablation: pd.DataFrame | None = None, steering: pd.DataFrame | None = None
) -> pd.DataFrame:
    table = ranking.copy()
    if ablation is not None:
        table = table.merge(ablation, on="feature_id", how="left", suffixes=("", "_ablation"))
    if steering is not None:
        table = table.merge(steering, on="feature_id", how="left", suffixes=("", "_steering"))
    return table
