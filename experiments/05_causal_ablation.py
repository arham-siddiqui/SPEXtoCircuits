from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_interpretability.evals.baselines import random_feature_ids
from speech_interpretability.interventions.ablation import evaluate_feature_ablation
from speech_interpretability.models.feature_extraction import load_activation_bundle
from speech_interpretability.probes.ridge_probe import train_ridge_probe
from speech_interpretability.sae.infer import encode_activations
from speech_interpretability.sae.io import load_sae


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate a ranked SAE feature and compare to random.")
    parser.add_argument("--activations", default="artifacts/activations/synthetic_mvp.npz")
    parser.add_argument("--targets", default="artifacts/activations/synthetic_targets.npz")
    parser.add_argument("--checkpoint", default="artifacts/sae/synthetic_layer2.pt")
    parser.add_argument("--ranking", default="reports/ranked_sae_features.csv")
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--output", default="reports/feature_ablation_effects.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import pandas as pd

    activations = load_activation_bundle(args.activations)[args.layer]
    targets = np.load(args.targets)["ema"]
    probe = train_ridge_probe(activations, targets, layer=args.layer, seed=args.seed).model
    model = load_sae(args.checkpoint)
    codes = encode_activations(model, activations)
    feature_id = int(pd.read_csv(args.ranking).iloc[0]["feature_id"])
    random_ids = random_feature_ids(codes.shape[1], exclude=feature_id, count=5, seed=args.seed)
    df = evaluate_feature_ablation(model, codes, probe, targets, feature_id, random_ids)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(df["condition"] + ":" + df["feature_id"].astype(str), df["pearson_drop"])
        ax.set_ylabel("Pearson drop")
        ax.set_title("Feature ablation effects")
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        figure_dir = Path(args.output).parent / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_dir / "feature_ablation_effects.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
