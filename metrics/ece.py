"""
metrics/ece.py — Adapted Expected Calibration Error (ECE).

Standard ECE bins predictions by confidence and measures the gap between
mean confidence and mean accuracy per bin. We adapt it for:
  - Multilingual settings (compute per language + aggregate)
  - Hedge interval inputs (uses midpoint; can also compute interval ECE)
  - Varying number of samples per bin
"""

import numpy as np
from scipy.stats import beta


def compute_ece(confidences, corrects, n_bins=10):
    """
    Compute Expected Calibration Error.

    Args:
        confidences: list/array of floats in [0, 1]
        corrects:    list/array of bools (1=correct, 0=incorrect)
        n_bins:      number of equal-width bins

    Returns:
        ece (float), bin_stats (list of dicts)
    """
    confidences = np.array(confidences, dtype=float)
    corrects = np.array(corrects, dtype=float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    n = len(confidences)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Include upper edge in last bin
        mask = (confidences >= lo) & (confidences < hi if i < n_bins - 1 else confidences <= hi)
        n_bin = mask.sum()

        if n_bin == 0:
            bin_stats.append({"bin": (lo, hi), "count": 0, "avg_conf": None,
                               "avg_acc": None, "calibration_gap": None})
            continue

        avg_conf = confidences[mask].mean()
        avg_acc = corrects[mask].mean()
        gap = abs(avg_conf - avg_acc)
        ece += (n_bin / n) * gap

        bin_stats.append({
            "bin": (lo, hi),
            "count": int(n_bin),
            "avg_conf": float(avg_conf),
            "avg_acc": float(avg_acc),
            "calibration_gap": float(gap),
        })

    return float(ece), bin_stats


def compute_ece_per_language(results_by_lang, n_bins=10):
    """
    Compute ECE for each language and a macro-averaged ECE.

    Args:
        results_by_lang: dict { lang -> list of result dicts }
                         Each result dict must have 'confidence' and 'correct'.
    Returns:
        dict { lang -> ece }, macro_ece (float)
    """
    per_lang = {}
    all_conf, all_correct = [], []

    for lang, results in results_by_lang.items():
        confs = [r["confidence"] for r in results]
        corrs = [r["correct"] for r in results]
        ece, _ = compute_ece(confs, corrs, n_bins)
        per_lang[lang] = ece
        all_conf.extend(confs)
        all_correct.extend(corrs)

    macro_ece = np.mean(list(per_lang.values()))
    return per_lang, float(macro_ece)


def compute_interval_ece(intervals, corrects, n_bins=10):
    """
    Adapted ECE for hedge interval predictions.

    For each bin, measures whether the ground-truth accuracy falls within
    the predicted probability interval, and penalises interval width.

    Args:
        intervals: list of (p_low, p_high) tuples
        corrects:  list of bools

    Returns:
        interval_ece (float) — average interval calibration error
    """
    intervals = np.array(intervals, dtype=float)   # (N, 2)
    corrects = np.array(corrects, dtype=float)
    midpoints = intervals.mean(axis=1)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    total_error = 0.0
    n = len(corrects)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (midpoints >= lo) & (midpoints < hi if i < n_bins - 1 else midpoints <= hi)
        n_bin = mask.sum()
        if n_bin == 0:
            continue

        avg_acc = corrects[mask].mean()
        bin_intervals = intervals[mask]

        # Check what fraction of intervals contain the empirical accuracy
        coverage = ((bin_intervals[:, 0] <= avg_acc) & (bin_intervals[:, 1] >= avg_acc)).mean()
        # Sharpness penalty: average interval width
        avg_width = (bin_intervals[:, 1] - bin_intervals[:, 0]).mean()

        # Error = (1 - coverage) + width penalty
        bin_error = (1 - coverage) + avg_width
        total_error += (n_bin / n) * bin_error

    return float(total_error)


def compute_distributional_ece(beta_params, corrects, n_bins=10):
    """
    Calculates ECE for distributional predictions (Beta distributions)
    as seen in arXiv:2410.04315.
    
    Args:
        beta_params: list of (alpha, beta) tuples
        corrects:    list/array of bools (1=correct, 0=incorrect)
        n_bins:      number of equal-width bins
    """
    _, _, _, _, _, _, ece = compute_distributional_reliability_profile(
        beta_params=beta_params,
        corrects=corrects,
        n_bins=n_bins,
    )
    return float(ece)


def compute_distributional_reliability_profile(beta_params, corrects, n_bins=100):
    """
    Compute distributional reliability profile and Dist-ECE from Beta predictions.

    Returns:
        (
            bin_edges,
            bin_centers,
            bin_masses,
            density,
            avg_conf,
            avg_acc,
            dist_ece,
        )
    """
    corrects = np.array(corrects, dtype=float)
    if len(beta_params) != len(corrects):
        raise ValueError(
            f"Length mismatch: beta_params={len(beta_params)}, corrects={len(corrects)}"
        )
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")

    alphas = np.array([p[0] for p in beta_params], dtype=float)
    betas = np.array([p[1] for p in beta_params], dtype=float)
    valid = (
        np.isfinite(alphas)
        & np.isfinite(betas)
        & (alphas > 0)
        & (betas > 0)
        & np.isfinite(corrects)
    )
    if not np.any(valid):
        raise ValueError("No valid beta/correct rows available for distributional profile.")

    alphas = alphas[valid]
    betas = betas[valid]
    corrects = corrects[valid]

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_masses = np.zeros(n_bins, dtype=float)
    bin_conf_integrals = np.zeros(n_bins, dtype=float)
    bin_acc_integrals = np.zeros(n_bins, dtype=float)

    for a, b, is_correct in zip(alphas, betas, corrects):
        cdfs = beta.cdf(bin_edges, a, b)

        # Identity: s * Beta(s; a, b) = (a/(a+b)) * Beta(s; a+1, b)
        mean_val = a / (a + b)
        cdfs_expected = beta.cdf(bin_edges, a + 1, b)

        mass = cdfs[1:] - cdfs[:-1]
        conf_integral = mean_val * (cdfs_expected[1:] - cdfs_expected[:-1])

        bin_masses += mass
        bin_conf_integrals += conf_integral
        if is_correct:
            bin_acc_integrals += mass

    #for a, b, is_correct in zip(alphas, betas, corrects):
       # cdfs = beta.cdf(bin_edges, a, b)
       # mass_per_bin = cdfs[1:] - cdfs[:-1]  # P(S ∈ I_m | X_n)
        
        # For confidence: E[S | S ∈ I_m, X_n] per bin
       # mean_val = a / (a + b)
       # cdfs_shifted = beta.cdf(bin_edges, a + 1, b)
       # conf_integral = mean_val * (cdfs_shifted[1:] - cdfs_shifted[:-1])
        
        # Conditional expectation per sample per bin
       # conditional_exp = np.zeros(n_bins)
       # nonzero_mass = mass_per_bin > 1e-10
       # conditional_exp[nonzero_mass] = conf_integral[nonzero_mass] / mass_per_bin[nonzero_mass]
        
        # Weight by P(S ∈ I_m | X_n) as per Eq. 7
       # bin_masses += mass_per_bin
       # bin_conf_integrals += mass_per_bin * conditional_exp  # ← KEY FIX
       # if is_correct:
          #  bin_acc_integrals += mass_per_bin

    avg_conf = np.full(n_bins, np.nan, dtype=float)
    avg_acc = np.full(n_bins, np.nan, dtype=float)
    nonzero = bin_masses > 1e-10
    avg_conf[nonzero] = bin_conf_integrals[nonzero] / bin_masses[nonzero]
    avg_acc[nonzero] = bin_acc_integrals[nonzero] / bin_masses[nonzero]

    total_mass = float(bin_masses.sum())
    if total_mass <= 1e-12:
        raise ValueError("Total distributional mass is ~0; cannot compute profile.")
    density = bin_masses / total_mass

    ece = 0.0
    for i in range(n_bins):
        if nonzero[i]:
            weight = bin_masses[i] / total_mass
            ece += weight * abs(avg_conf[i] - avg_acc[i])

    return (
        bin_edges,
        bin_centers,
        bin_masses,
        density,
        avg_conf,
        avg_acc,
        float(ece),
    )
