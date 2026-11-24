"""
metrics/brier_score.py — Brier score for probabilistic predictions.

The Brier score is the mean squared error between predicted probabilities
and observed outcomes. Lower is better (0.0 is perfect).
"""

import numpy as np


def compute_brier_score(probabilities, outcomes):
    """
    Compute the Brier score.

    Args:
        probabilities: list/array of predicted probabilities in [0, 1]
        outcomes:      list/array of observed outcomes (typically 0/1)

    Returns:
        brier_score (float)
    """
    p = np.array(probabilities, dtype=float)
    y = np.array(outcomes, dtype=float)

    if p.shape[0] != y.shape[0]:
        raise ValueError(
            f"Length mismatch: got {p.shape[0]} probabilities and {y.shape[0]} outcomes."
        )
    if p.size == 0:
        raise ValueError("Cannot compute Brier score on empty inputs.")

    p = np.clip(p, 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_brier_score_per_language(results_by_lang):
    """
    Compute Brier score per language and macro average.

    Args:
        results_by_lang: dict { lang -> list of result dicts }
                         Each result dict must have 'confidence' and 'correct'.

    Returns:
        per_lang dict, macro_brier (float)
    """
    per_lang = {}
    for lang, results in results_by_lang.items():
        probs = [r["confidence"] for r in results]
        outcomes = [r["correct"] for r in results]
        per_lang[lang] = compute_brier_score(probs, outcomes)

    macro_brier = float(np.mean(list(per_lang.values()))) if per_lang else None
    return per_lang, macro_brier
