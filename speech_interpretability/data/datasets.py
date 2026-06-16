from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UtteranceRecord:
    utterance_id: str
    speaker: str
    duration_s: float
    audio_path: str | None = None


def make_synthetic_articulation_dataset(
    num_utterances: int = 12,
    num_layers: int = 5,
    frames_per_utterance: int = 80,
    hidden_dim: int = 32,
    ema_dim: int = 4,
    seed: int = 0,
) -> dict[str, object]:
    """Create deterministic activations with middle-layer articulatory structure."""

    rng = np.random.default_rng(seed)
    total_frames = num_utterances * frames_per_utterance
    t = np.linspace(0, num_utterances * 2 * np.pi, total_frames)
    concepts = np.stack(
        [
            np.sin(t),
            np.cos(0.7 * t + 0.3),
            np.sin(1.7 * t) > 0,
            np.maximum(0, np.sin(0.35 * t - 0.5)),
        ],
        axis=1,
    ).astype(np.float32)
    concepts += 0.05 * rng.normal(size=concepts.shape).astype(np.float32)
    ema = concepts[:, :ema_dim]
    activations = {}
    for layer in range(num_layers):
        concept_weight = 0.15 + 1.8 * np.exp(-((layer - 2) ** 2) / 1.2)
        projection = rng.normal(size=(concepts.shape[1], hidden_dim)).astype(np.float64)
        noise = rng.normal(scale=0.6, size=(total_frames, hidden_dim)).astype(np.float32)
        signal = np.einsum("nf,fh->nh", concepts.astype(np.float64), projection).astype(np.float32)
        activations[layer] = concept_weight * signal + noise
    utterance_ids = np.repeat([f"utt_{idx:03d}" for idx in range(num_utterances)], frames_per_utterance)
    frame_index = np.tile(np.arange(frames_per_utterance), num_utterances)
    return {
        "activations": activations,
        "ema": ema.astype(np.float32),
        "utterance_ids": utterance_ids,
        "frame_index": frame_index,
        "sample_rate": 16_000,
        "model_name": "synthetic-speech-ssl",
    }
