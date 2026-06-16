from __future__ import annotations

import numpy as np


def activation_frequency_shift(source_codes: np.ndarray, target_codes: np.ndarray) -> float:
    source_freq = (source_codes > 1e-6).mean(axis=0)
    target_freq = (target_codes > 1e-6).mean(axis=0)
    return float(np.mean(np.abs(source_freq - target_freq)))
