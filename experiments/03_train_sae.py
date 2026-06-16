from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_interpretability.models.feature_extraction import load_activation_bundle
from speech_interpretability.sae.train import save_sae, train_sae


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one sparse autoencoder on a selected layer.")
    parser.add_argument("--activations", default="artifacts/activations/synthetic_mvp.npz")
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--checkpoint", default="artifacts/sae/synthetic_layer2.pt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--expansion-factor", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    activations = load_activation_bundle(args.activations)[args.layer]
    model, metrics = train_sae(
        activations,
        expansion_factor=args.expansion_factor,
        sparsity_coefficient=args.sparsity,
        steps=args.steps,
        seed=args.seed,
    )
    path = save_sae(model, args.checkpoint, metrics)
    Path(args.checkpoint).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved SAE to {path}")
    print(metrics)


if __name__ == "__main__":
    main()
