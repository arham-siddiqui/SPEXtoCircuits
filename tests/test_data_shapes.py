from speech_interpretability.data.align import align_continuous_trace, align_interval_labels, frame_times
from speech_interpretability.data.datasets import make_synthetic_articulation_dataset


def test_synthetic_dataset_shapes():
    dataset = make_synthetic_articulation_dataset(num_utterances=2, frames_per_utterance=10)
    assert dataset["ema"].shape == (20, 4)
    assert dataset["activations"][0].shape == (20, 32)
    assert len(dataset["utterance_ids"]) == 20


def test_alignment_helpers():
    source_t = frame_times(5, 1.0)
    target_t = frame_times(3, 1.0)
    values = source_t[:, None]
    aligned = align_continuous_trace(source_t, values, target_t)
    labels = align_interval_labels([(0.0, 0.5, "a"), (0.5, 1.0, "b")], target_t)
    assert aligned.shape == (3, 1)
    assert labels.tolist() == ["a", "a", "b"]
