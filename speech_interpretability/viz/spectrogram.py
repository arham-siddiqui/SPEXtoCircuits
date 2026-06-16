from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from speech_interpretability.utils.paths import ensure_dir


def plot_waveform(waveform: np.ndarray, sample_rate: int, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    time = np.arange(len(waveform)) / sample_rate
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.plot(time, waveform)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
