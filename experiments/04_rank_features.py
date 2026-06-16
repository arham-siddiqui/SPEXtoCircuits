from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_interpretability.circuits.feature_ranking import feature_target_correlations, top_activating_frames
from speech_interpretability.models.feature_extraction import load_activation_bundle
from speech_interpretability.sae.infer import encode_activations
from speech_interpretability.sae.io import load_sae
from speech_interpretability.sae.metrics import sae_activation_metrics
from speech_interpretability.viz.timeline import plot_feature_and_target


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank SAE features by articulatory target correlation.")
    parser.add_argument("--activations", default="artifacts/activations/synthetic_mvp.npz")
    parser.add_argument("--targets", default="artifacts/activations/synthetic_targets.npz")
    parser.add_argument("--checkpoint", default="artifacts/sae/synthetic_layer2.pt")
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    activations = load_activation_bundle(args.activations)[args.layer]
    targets = np.load(args.targets)["ema"]
    model = load_sae(args.checkpoint)
    codes = encode_activations(model, activations)
    ranking = feature_target_correlations(
        codes, targets, target_names=[f"ema_{idx}" for idx in range(targets.shape[1])]
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(out_dir / "ranked_sae_features.csv", index=False)
    top = ranking.iloc[0]
    top_activating_frames(codes, int(top.feature_id)).to_csv(
        out_dir / "top_activating_frames.csv", index=False
    )
    plot_feature_and_target(
        codes[:250, int(top.feature_id)],
        targets[:250, int(str(top.target).split("_")[1])],
        out_dir / "figures" / "top_feature_timeline.png",
        f"Feature {int(top.feature_id)} vs {top.target}",
    )
    print(ranking.head(10).to_string(index=False))
    print(sae_activation_metrics(codes))


if __name__ == "__main__":
    main()
