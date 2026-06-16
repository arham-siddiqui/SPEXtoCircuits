import numpy as np

from speech_interpretability.interventions.ablation import ablate_feature_codes
from speech_interpretability.interventions.patching import patch_feature_subset
from speech_interpretability.interventions.steering import steer_feature_codes


def test_ablation_steering_and_patching():
    codes = np.ones((4, 6), dtype=np.float32)
    ablated = ablate_feature_codes(codes, 2)
    assert np.all(ablated[:, 2] == 0.0)
    steered = steer_feature_codes(codes, 3, alpha=2.0)
    assert np.all(steered[:, 3] >= codes[:, 3])
    donor = np.zeros_like(codes)
    patched = patch_feature_subset(codes, donor, [1, 4])
    assert np.all(patched[:, [1, 4]] == 0.0)
    assert np.all(patched[:, [0, 2, 3, 5]] == 1.0)
