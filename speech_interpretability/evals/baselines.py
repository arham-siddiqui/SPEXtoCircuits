from __future__ import annotations

import numpy as np


def random_feature_ids(num_features: int, exclude: int, count: int = 5, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    candidates = np.asarray([idx for idx in range(num_features) if idx != exclude])
    count = min(count, len(candidates))
    return rng.choice(candidates, size=count, replace=False).tolist()
