from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_interpretability.models.feature_extraction import load_activation_bundle
from speech_interpretability.probes.eval_probe import best_layer, probe_results_to_frame
from speech_interpretability.probes.ridge_probe import run_layerwise_ridge
from speech_interpretability.viz.timeline import plot_layerwise_metric

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Train layer-wise ridge probes for EMA-like targets.")
    parser.add_argument("--activations", default="artifacts/activations/synthetic_mvp.npz")
    parser.add_argument("--targets", default="artifacts/activations/synthetic_targets.npz")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    activations = load_activation_bundle(args.activations)
    targets = np.load(args.targets)["ema"]
    results = run_layerwise_ridge(activations, targets, seed=args.seed)
    df = probe_results_to_frame(results)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "layerwise_probe_results.csv", index=False)
    plot_layerwise_metric(df, out_dir / "figures" / "layerwise_ema_probe.png")
    print(df.to_string(index=False))
    print(f"Best layer: {best_layer(results)}")


if __name__ == "__main__":
    main()
