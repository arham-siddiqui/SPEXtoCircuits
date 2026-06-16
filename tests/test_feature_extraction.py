from pathlib import Path

from speech_interpretability.data.datasets import make_synthetic_articulation_dataset
from speech_interpretability.models.feature_extraction import load_activation_bundle, save_activation_bundle


def test_activation_bundle_roundtrip(tmp_path: Path):
    dataset = make_synthetic_articulation_dataset(num_utterances=1, frames_per_utterance=8)
    path = save_activation_bundle(tmp_path / "acts.npz", dataset["activations"])
    loaded = load_activation_bundle(path)
    assert sorted(loaded) == sorted(dataset["activations"])
    assert loaded[2].shape == dataset["activations"][2].shape
