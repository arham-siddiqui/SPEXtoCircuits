from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_ema_csv(path: str | Path, time_column: str = "time") -> tuple[pd.Series, pd.DataFrame]:
    """Load a generic EMA CSV with one time column and sensor columns.

    MOCHA-TIMIT/mngu0 adapters can normalize their native formats into this shape.
    """

    df = pd.read_csv(path)
    if time_column not in df.columns:
        raise ValueError(f"Expected EMA time column {time_column!r}; got {list(df.columns)}")
    values = df.drop(columns=[time_column]).interpolate(limit_direction="both")
    return df[time_column], values
