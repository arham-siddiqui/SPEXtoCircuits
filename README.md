# Causal Interpretability of Speech SSL Representations

Tools for probing and intervening on hidden states from speech self-supervised models.

The main workflow:

1. Extract hidden states from HuBERT or Wav2Vec 2.0.
2. Train layer-wise probes for articulatory or aligned speech labels.
3. Train a sparse autoencoder on a selected layer.
4. Rank SAE features by correlation with labels or trajectories.
5. Test selected features with ablation and steering.

The code is organized so the same pipeline can run on real EMA/alignment data or on
the included synthetic fixture used for smoke tests.

## Background

The project builds on work showing that speech SSL models encode articulatory,
phonetic, and syllabic structure:

- Cho et al., *Evidence of Vocal Tract Articulation in Self-Supervised Learning of Speech*, ICASSP 2023.
- Cho et al., *Self-Supervised Models of Speech Infer Universal Articulatory Kinematics*, ICASSP 2024.
- Li et al., *Dissecting neural computations in the human auditory pathway using deep neural networks for speech*, Nature Neuroscience 2023.
- Cho et al., *Sylber: Syllabic Embedding Representation of Speech from Raw Audio*, ICLR 2025.

The goal here is to move past decodability and ask whether sparse internal features
have a measurable causal role in those decoded variables.

## Setup

```bash
python3 -m pip install -e ".[dev]"
```

For real model extraction, install the full dependency set:

```bash
python3 -m pip install -r requirements.txt
```

## Quick Run

This runs the pipeline on synthetic activations and EMA-like targets:

```bash
python3 experiments/01_extract_hidden_states.py --synthetic
python3 experiments/02_train_articulation_probes.py
python3 experiments/03_train_sae.py --steps 500
python3 experiments/04_rank_features.py
python3 experiments/05_causal_ablation.py
python3 experiments/06_feature_steering.py
```

Outputs are written to `artifacts/` and `reports/`:

- `reports/layerwise_probe_results.csv`
- `reports/figures/layerwise_ema_probe.png`
- `artifacts/sae/synthetic_layer2.pt`
- `reports/ranked_sae_features.csv`
- `reports/top_activating_frames.csv`
- `reports/feature_ablation_effects.csv`
- `reports/feature_steering_effects.csv`

The synthetic data is only for checking the pipeline. Use real EMA, phoneme, or
syllable alignments for actual experiments.

## Data

Supported input format:

- 16 kHz mono WAV files.
- Continuous label traces, such as EMA, with timestamps.
- Optional interval labels for phonemes or syllables.

Useful public articulatory datasets:

- MOCHA-TIMIT
- mngu0
- USC-TIMIT

Relevant modules:

- `speech_interpretability.data.preprocess_audio`
- `speech_interpretability.data.preprocess_ema`
- `speech_interpretability.data.align`
- `speech_interpretability.models.feature_extraction`

## Layout

```text
speech_interpretability/
  data/            audio, EMA, alignment, synthetic data
  models/          model loading and hidden-state extraction
  probes/          ridge and phoneme probes
  sae/             sparse autoencoder training and inference
  interventions/   ablation, steering, patching
  circuits/        feature ranking and causal score tables
  evals/           metrics and baselines
  viz/             plots and dashboard entrypoint
experiments/       runnable pipeline steps
configs/           model, data, SAE, and experiment defaults
tests/             unit tests
```

## Tests

```bash
python3 -m pytest
```

## Notes

Feature labels should stay tentative unless they survive causal tests and held-out
evaluation. For example, use “feature associated with jaw opening” rather than
claiming a feature directly represents jaw movement.
