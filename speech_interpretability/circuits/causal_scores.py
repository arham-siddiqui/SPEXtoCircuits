from __future__ import annotations


def specificity_score(target_effect: float, off_target_effect: float, eps: float = 1e-8) -> float:
    return float(abs(target_effect) / (abs(off_target_effect) + eps))


def causal_interpretability_score(
    concept_alignment: float,
    necessity: float,
    specificity: float,
    transfer: float = 1.0,
) -> float:
    return float(abs(concept_alignment) * max(0.0, necessity) * max(0.0, specificity) * transfer)
