from __future__ import annotations

from pathlib import Path

import numpy as np


def normalize_waveform(waveform: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    peak = np.max(np.abs(waveform))
    return waveform if peak < eps else waveform / peak


def load_audio(path: str | Path, target_sample_rate: int = 16_000) -> tuple[np.ndarray, int]:
    """Load a WAV file when optional audio dependencies are installed."""

    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("Install soundfile to load audio files.") from exc

    waveform, sample_rate = sf.read(path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != target_sample_rate:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install scipy to resample audio.") from exc
        gcd = np.gcd(sample_rate, target_sample_rate)
        waveform = resample_poly(waveform, target_sample_rate // gcd, sample_rate // gcd)
        sample_rate = target_sample_rate
    return normalize_waveform(waveform), sample_rate
