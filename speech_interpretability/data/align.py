from __future__ import annotations

import numpy as np


def frame_times(num_frames: int, duration_s: float) -> np.ndarray:
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    return np.linspace(0.0, duration_s, num_frames, endpoint=False)


def align_continuous_trace(
    source_times: np.ndarray, values: np.ndarray, target_times: np.ndarray
) -> np.ndarray:
    """Interpolate continuous EMA-like traces onto hidden-state frame times."""

    source_times = np.asarray(source_times)
    values = np.asarray(values)
    target_times = np.asarray(target_times)
    if values.ndim == 1:
        values = values[:, None]
    aligned = [np.interp(target_times, source_times, values[:, dim]) for dim in range(values.shape[1])]
    return np.stack(aligned, axis=1)


def align_interval_labels(
    intervals: list[tuple[float, float, str]], target_times: np.ndarray, fill: str = "sil"
) -> np.ndarray:
    labels = np.full(len(target_times), fill, dtype=object)
    for start, end, label in intervals:
        mask = (target_times >= start) & (target_times < end)
        labels[mask] = label
    return labels
