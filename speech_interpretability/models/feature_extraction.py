from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from speech_interpretability.data.preprocess_audio import load_audio
from speech_interpretability.models.loaders import SpeechModelBundle
from speech_interpretability.utils.paths import ensure_dir


@torch.inference_mode()
def extract_hidden_states_from_waveform(
    waveform: np.ndarray, bundle: SpeechModelBundle, device: str = "cpu"
) -> dict[int, np.ndarray]:
    inputs = bundle.processor(
        waveform,
        sampling_rate=bundle.sample_rate,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    outputs = bundle.model(**inputs, output_hidden_states=True)
    return {
        layer: hidden.squeeze(0).detach().cpu().numpy().astype(np.float32)
        for layer, hidden in enumerate(outputs.hidden_states)
    }


def extract_hidden_states_for_wavs(
    wav_paths: list[str | Path], bundle: SpeechModelBundle, output_dir: str | Path, device: str = "cpu"
) -> list[Path]:
    output_dir = ensure_dir(output_dir)
    saved = []
    for path in wav_paths:
        waveform, _ = load_audio(path, bundle.sample_rate)
        states = extract_hidden_states_from_waveform(waveform, bundle, device=device)
        out_path = output_dir / f"{Path(path).stem}.npz"
        np.savez_compressed(out_path, **{f"layer_{k}": v for k, v in states.items()})
        saved.append(out_path)
    return saved


def save_activation_bundle(path: str | Path, activations: dict[int, np.ndarray], **metadata: object) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    arrays = {f"layer_{layer}": value for layer, value in activations.items()}
    arrays["metadata"] = np.asarray(metadata, dtype=object)
    np.savez_compressed(path, **arrays)
    return path


def load_activation_bundle(path: str | Path) -> dict[int, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {
            int(key.split("_")[1]): data[key].astype(np.float32)
            for key in data.files
            if key.startswith("layer_")
        }
