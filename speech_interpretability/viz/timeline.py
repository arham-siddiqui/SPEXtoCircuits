from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from speech_interpretability.utils.paths import ensure_dir


def plot_layerwise_metric(df, output_path: str | Path, metric: str = "pearson_mean") -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["layer"], df[metric], marker="o")
    ax.set_xlabel("Layer")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title("Layer-wise articulatory probe")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_feature_and_target(
    feature: np.ndarray, target: np.ndarray, output_path: str | Path, title: str
) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    fig, ax1 = plt.subplots(figsize=(9, 3))
    ax1.plot(feature, color="tab:blue", label="SAE feature")
    ax2 = ax1.twinx()
    ax2.plot(target, color="tab:red", alpha=0.7, label="target")
    ax1.set_title(title)
    ax1.set_xlabel("Frame")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
