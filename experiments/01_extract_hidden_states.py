from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_interpretability.data.datasets import make_synthetic_articulation_dataset
from speech_interpretability.models.feature_extraction import save_activation_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract or synthesize hidden-state activations.")
    parser.add_argument("--output", default="artifacts/activations/synthetic_mvp.npz")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic data.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.synthetic:
        raise SystemExit(
            "Real HuBERT/Wav2Vec extraction is implemented in speech_interpretability.models.feature_extraction. "
            "Install transformers/torchaudio and pass WAV paths in a project-specific driver, or use "
            "`--synthetic` for a local pipeline check."
        )

    dataset = make_synthetic_articulation_dataset(seed=args.seed)
    path = save_activation_bundle(
        args.output,
        dataset["activations"],
        model_name=dataset["model_name"],
        sample_rate=dataset["sample_rate"],
    )
    np.savez_compressed(
        Path(args.output).with_name("synthetic_targets.npz"),
        ema=dataset["ema"],
        utterance_ids=dataset["utterance_ids"],
        frame_index=dataset["frame_index"],
    )
    print(f"Saved activations to {path}")


if __name__ == "__main__":
    main()
