"""
metrics/auroc.py — AUROC for confidence discriminability.

AUROC measures how well confidence scores rank correct answers above
incorrect ones. AUROC = 0.5 means random; 1.0 means perfect discrimination.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auroc(confidences, corrects):
    """
    Compute AUROC treating correctness as the binary label.

    Args:
        confidences: list/array of floats in [0, 1]
        corrects:    list/array of bools or 0/1 ints

    Returns:
        auroc (float), or None if only one class present
    """
    y_score = np.array(confidences, dtype=float)
    y_true = np.array(corrects, dtype=int)

    if len(np.unique(y_true)) < 2:
        return None  # AUROC undefined with a single class

    return float(roc_auc_score(y_true, y_score))


def compute_auroc_per_language(results_by_lang):
    """
    Compute AUROC per language and macro average.

    Args:
        results_by_lang: dict { lang -> list of result dicts }
    Returns:
        per_lang dict, macro_auroc (float)
    """
    per_lang = {}
    for lang, results in results_by_lang.items():
        confs = [r["confidence"] for r in results]
        corrs = [r["correct"] for r in results]
        auroc = compute_auroc(confs, corrs)
        per_lang[lang] = auroc

    valid = [v for v in per_lang.values() if v is not None]
    macro = float(np.mean(valid)) if valid else None
    return per_lang, macro
