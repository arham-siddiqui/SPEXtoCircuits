from __future__ import annotations

import numpy as np


def patch_feature_subset(
    receiver_codes: np.ndarray, donor_codes: np.ndarray, feature_ids: list[int]
) -> np.ndarray:
    if receiver_codes.shape != donor_codes.shape:
        raise ValueError("receiver_codes and donor_codes must have the same shape")
    patched = receiver_codes.copy()
    patched[:, feature_ids] = donor_codes[:, feature_ids]
    return patched
