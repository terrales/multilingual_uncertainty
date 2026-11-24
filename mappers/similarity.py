"""
mappers/similarity.py

Embedding + similarity mapper:
- Train by storing embeddings of annotated uncertainty expressions.
- Predict by weighted kNN over nearest expressions.
- Return both (mean, std) and (alpha, beta) for Beta distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from mappers.mask_answer import mask_expression, row_choices


CERTAINTY_TO_MEAN_STD: Dict[str, Tuple[float, float]] = {
    "high": (0.90, 0.06),
    "moderate": (0.70, 0.10),
    "low": (0.50, 0.12),
    "uncertain": (0.30, 0.12),
    "lowest": (0.10, 0.06),
}


def mean_std_to_alpha_beta(mean: float, std: float, eps: float = 1e-6) -> Tuple[float, float]:
    """
    Convert (mean, std) on [0, 1] to Beta(alpha, beta).
    """
    m = float(np.clip(mean, eps, 1.0 - eps))
    s = float(max(std, eps))
    var = s * s
    max_var = m * (1.0 - m) - eps
    var = min(var, max_var)
    concentration = (m * (1.0 - m) / max(var, eps)) - 1.0
    alpha = max(m * concentration, eps)
    beta = max((1.0 - m) * concentration, eps)
    return alpha, beta


def alpha_beta_to_mean_std(alpha: float, beta: float, eps: float = 1e-6) -> Tuple[float, float]:
    """
    Convert Beta(alpha, beta) to (mean, std).
    """
    a = max(float(alpha), eps)
    b = max(float(beta), eps)
    mean = a / (a + b)
    var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
    std = float(np.sqrt(max(var, eps)))
    return float(mean), std


def _get_float_from_keys(row: Dict[str, str], keys: Sequence[str]) -> Optional[float]:
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            try:
                return float(row[k])
            except (TypeError, ValueError):
                continue
    return None


def _intervals_to_mean_std(intervals: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """
    Approximate mean/std from multiple annotator confidence intervals on [0,1].

    Each interval contributes:
    - midpoint as annotator location estimate
    - width-derived uniform variance as within-annotator uncertainty
    """
    arr = np.array(intervals, dtype=np.float32)
    lower = arr[:, 0]
    upper = arr[:, 1]
    midpoints = 0.5 * (lower + upper)
    within_var = np.square(upper - lower) / 12.0
    between_var = float(np.var(midpoints, ddof=1 if len(midpoints) > 1 else 0))
    mean = float(np.mean(midpoints))
    var = float(np.mean(within_var) + max(between_var, 0.0))
    std = float(np.sqrt(max(var, 1e-8)))
    mean = float(np.clip(mean, 1e-4, 1.0 - 1e-4))
    std = float(np.clip(std, 1e-4, 0.49))
    return mean, std


def _extract_intervals_from_row(
    row: Dict[str, str],
    interval_pair_keys: Sequence[Tuple[str, str]],
) -> List[Tuple[float, float]]:
    intervals: List[Tuple[float, float]] = []
    for lower_key, upper_key in interval_pair_keys:
        lower = _get_float_from_keys(row, (lower_key,))
        upper = _get_float_from_keys(row, (upper_key,))
        if lower is None or upper is None:
            continue
        lo = float(np.clip(lower, 0.0, 1.0))
        hi = float(np.clip(upper, 0.0, 1.0))
        if hi < lo:
            lo, hi = hi, lo
        intervals.append((lo, hi))
    return intervals


def row_to_targets(
    row: Dict[str, str],
    *,
    allow_discrete_fallback: bool = True,
    mean_keys: Sequence[str] = (
        "mean",
        "Mean",
        "target_mean",
        "confidence_mean",
        "mu",
    ),
    std_keys: Sequence[str] = (
        "std",
        "Std",
        "target_std",
        "confidence_std",
        "sigma",
    ),
    alpha_keys: Sequence[str] = ("alpha", "Alpha", "target_alpha"),
    beta_keys: Sequence[str] = ("beta", "Beta", "target_beta"),
    interval_pair_keys: Sequence[Tuple[str, str]] = tuple(
        [(f"ci{i}_lb", f"ci{i}_ub") for i in range(1, 11)]
        + [(f"interval_{i}_lb", f"interval_{i}_ub") for i in range(1, 11)]
    ),
) -> Tuple[float, float]:
    """
    Resolve training/eval targets from a row.

    Priority:
    1) direct continuous labels: mean/std
    2) Beta labels: alpha/beta (converted to mean/std)
    3) interval annotations (e.g., ci1_lb/ci1_ub ... ci10_lb/ci10_ub)
    4) optional fallback from discrete certainty level mapping
    """
    mean = _get_float_from_keys(row, mean_keys)
    std = _get_float_from_keys(row, std_keys)
    if mean is not None and std is not None:
        mean = float(np.clip(mean, 1e-4, 1.0 - 1e-4))
        std = float(np.clip(std, 1e-4, 0.49))
        return mean, std

    alpha = _get_float_from_keys(row, alpha_keys)
    beta = _get_float_from_keys(row, beta_keys)
    if alpha is not None and beta is not None:
        mean, std = alpha_beta_to_mean_std(alpha, beta)
        mean = float(np.clip(mean, 1e-4, 1.0 - 1e-4))
        std = float(np.clip(std, 1e-4, 0.49))
        return mean, std

    intervals = _extract_intervals_from_row(row, interval_pair_keys)
    if intervals:
        return _intervals_to_mean_std(intervals)

    if allow_discrete_fallback:
        level = str(row.get("Certainty_Level", "")).strip().lower()
        if level in CERTAINTY_TO_MEAN_STD:
            return CERTAINTY_TO_MEAN_STD[level]
        return 0.5, 0.15

    raise ValueError(
        "Row has no continuous target labels. Provide either (mean,std), "
        "(alpha,beta), interval annotations, or enable discrete fallback."
    )


@dataclass
class SimilarityMapperConfig:
    model_name: str = "intfloat/multilingual-e5-large-instruct"
    k: int = 7
    temperature: float = 0.03
    mask_letters: bool = True
    mask_choices: bool = False
    use_instruction: bool = True
    certainty_instruction: str = (
        "Represent the sentence based only on the degree of certainty or uncertainty "
        "expressed, ignoring the topic or subject matter entirely."
    )
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    allow_discrete_fallback: bool = False
    log_topk_matches: bool = False
    # Two-head controls. When enabled, mean/std can use separate neighbor selection
    # and aggregation/calibration behavior.
    two_head: bool = False
    k_mean: Optional[int] = None
    k_std: Optional[int] = None
    temperature_mean: Optional[float] = None
    temperature_std: Optional[float] = None
    aggregation_mean: str = "weighted_mean"
    aggregation_std: str = "weighted_mean"
    mean_calibration_slope: float = 1.0
    mean_calibration_intercept: float = 0.0
    std_calibration_slope: float = 1.0
    std_calibration_intercept: float = 0.0


class SimilarityMapper:
    def __init__(self, config: Optional[SimilarityMapperConfig] = None):
        self.config = config or SimilarityMapperConfig()
        self.embedder = self._build_embedder()
        self.train_rows: List[Dict[str, str]] = []
        self.train_emb: Optional[np.ndarray] = None
        self.train_targets: Optional[np.ndarray] = None

    def _build_embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install sentence-transformers for SimilarityMapper "
                "(pip install sentence-transformers)."
            ) from exc
        return SentenceTransformer(self.config.model_name)

    def _prep_text(self, row_or_text, choices: Optional[Iterable[str]] = None) -> str:
        if isinstance(row_or_text, dict):
            text = str(row_or_text.get("LLM_Answer", ""))
            if choices is None:
                choices = row_choices(row_or_text)
        else:
            text = str(row_or_text)
        return mask_expression(
            text,
            mask_letters=self.config.mask_letters,
            mask_choices=self.config.mask_choices,
            choices=choices,
        )

    def _format_for_embedding(self, text: str, *, is_query: bool) -> str:
        """
        Build an instruction-aware embedding input.

        For E5-style models:
        - passage texts are prefixed with "passage: "
        - query texts are prefixed with "query: "
        """
        if not self.config.use_instruction:
            return text

        prefix = self.config.query_prefix if is_query else self.config.passage_prefix
        instr = self.config.certainty_instruction.strip()
        if instr:
            return f"{prefix}Instruct: {instr}\nText: {text}"
        return f"{prefix}{text}"

    def fit(self, rows: Sequence[Dict[str, str]]) -> "SimilarityMapper":
        self.train_rows = list(rows)
        texts = [
            self._format_for_embedding(self._prep_text(r), is_query=False)
            for r in self.train_rows
        ]
        self.train_emb = self.embedder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        self.train_targets = np.array(
            [
                row_to_targets(
                    r,
                    allow_discrete_fallback=self.config.allow_discrete_fallback,
                )
                for r in self.train_rows
            ],
            dtype=np.float32,
        )
        return self

    def predict_mean_std(
        self,
        text: str,
        *,
        choices: Optional[Iterable[str]] = None,
    ) -> Tuple[float, float]:
        """
        find similar uncertainty phrases from training, then average their labels, weighted by similarity.
        It takes top k most similar training rows.
        It turns their similarities into soft weights with temperature-scaled softmax:
            higher similarity => higher weight
            lower temperature => sharper weighting
        It predicts by weighted averaging their target vectors [mean, std].
        It clips outputs to valid ranges:
            mean in (0,1)
            std in (0,0.49]
        """
        if self.train_emb is None or self.train_targets is None:
            raise RuntimeError("Call fit(...) before predict.")

        q_text = self._format_for_embedding(
            self._prep_text(text, choices=choices),
            is_query=True,
        )
        q_emb = self.embedder.encode(
            [q_text], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        sims = self.train_emb @ q_emb

        mean_k = int(self.config.k_mean if self.config.k_mean is not None else self.config.k)
        std_k = int(self.config.k_std if self.config.k_std is not None else self.config.k)
        mean_temp = float(
            self.config.temperature_mean
            if self.config.temperature_mean is not None
            else self.config.temperature
        )
        std_temp = float(
            self.config.temperature_std
            if self.config.temperature_std is not None
            else self.config.temperature
        )

        mean_idx, mean_top_sims, mean_weights = self._select_neighbors(
            sims=sims,
            k=mean_k,
            temperature=mean_temp,
        )
        if self.config.two_head:
            std_idx, std_top_sims, std_weights = self._select_neighbors(
                sims=sims,
                k=std_k,
                temperature=std_temp,
            )
        else:
            std_idx, std_top_sims, std_weights = mean_idx, mean_top_sims, mean_weights

        mean_targets = self.train_targets[mean_idx, 0]
        std_targets = self.train_targets[std_idx, 1]

        raw_mean = self._aggregate_head(
            values=mean_targets,
            weights=mean_weights,
            mode=self.config.aggregation_mean,
        )
        raw_std = self._aggregate_head(
            values=std_targets,
            weights=std_weights,
            mode=self.config.aggregation_std,
        )

        mean = (raw_mean * float(self.config.mean_calibration_slope)) + float(
            self.config.mean_calibration_intercept
        )
        std = (raw_std * float(self.config.std_calibration_slope)) + float(
            self.config.std_calibration_intercept
        )

        if self.config.log_topk_matches:
            self._log_topk(
                text=text,
                head_name="mean",
                idx=mean_idx,
                top_sims=mean_top_sims,
                weights=mean_weights,
            )
            if self.config.two_head:
                self._log_topk(
                    text=text,
                    head_name="std",
                    idx=std_idx,
                    top_sims=std_top_sims,
                    weights=std_weights,
                )

        if not np.isfinite(mean) or not np.isfinite(std):
            raise RuntimeError("SimilarityMapper prediction produced non-finite values.")
        mean = float(np.clip(mean, 1e-4, 1.0 - 1e-4))
        std = float(np.clip(std, 1e-4, 0.49))
        return mean, std

    def _select_neighbors(
        self,
        *,
        sims: np.ndarray,
        k: int,
        temperature: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = min(int(k), len(sims))
        if k <= 0:
            raise RuntimeError("No training rows available for similarity mapping.")
        idx = np.argpartition(-sims, k - 1)[:k]
        top_sims = sims[idx]

        # Stable softmax to avoid overflow with sharp temperatures.
        temp = max(float(temperature), 1e-6)
        logits = top_sims / temp
        logits = logits - np.max(logits)
        weights = np.exp(logits)
        weight_sum = np.sum(weights)
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise RuntimeError("SimilarityMapper produced invalid softmax weights.")
        weights = weights / weight_sum
        return idx, top_sims, weights

    def _aggregate_head(
        self,
        *,
        values: np.ndarray,
        weights: np.ndarray,
        mode: str,
    ) -> float:
        m = str(mode).strip().lower()
        if m == "weighted_mean":
            return float(np.sum(values * weights))
        if m == "weighted_median":
            return float(self._weighted_median(values, weights))
        raise ValueError(
            f"Unsupported aggregation mode '{mode}'. "
            "Use 'weighted_mean' or 'weighted_median'."
        )

    @staticmethod
    def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
        order = np.argsort(values)
        vals = values[order]
        w = weights[order]
        cdf = np.cumsum(w)
        j = int(np.searchsorted(cdf, 0.5, side="left"))
        j = min(max(j, 0), len(vals) - 1)
        return float(vals[j])

    def _log_topk(
        self,
        *,
        text: str,
        head_name: str,
        idx: np.ndarray,
        top_sims: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        order = np.argsort(-top_sims)
        print(f"\n[SimilarityMapper] Top-k nearest expressions ({head_name} head)")
        print(f"query: {str(text).strip()}")
        for rank, pos in enumerate(order, start=1):
            train_idx = int(idx[pos])
            train_row = self.train_rows[train_idx] if train_idx < len(self.train_rows) else {}
            train_text = str(train_row.get("LLM_Answer", "")).strip()
            target_mean = float(self.train_targets[train_idx][0])
            target_std = float(self.train_targets[train_idx][1])
            print(
                f"  {rank}. sim={float(top_sims[pos]):.6f} "
                f"weight={float(weights[pos]):.6f} "
                f"mean={target_mean:.6f} std={target_std:.6f} | "
                f"expr={train_text}"
            )

    def predict_distribution(
        self,
        text: str,
        *,
        choices: Optional[Iterable[str]] = None,
    ) -> Dict[str, float]:
        mean, std = self.predict_mean_std(text, choices=choices)
        alpha, beta = mean_std_to_alpha_beta(mean, std)
        if not np.isfinite(alpha) or not np.isfinite(beta):
            raise RuntimeError("SimilarityMapper Beta conversion produced non-finite values.")
        return {
            "mean": mean,
            "std": std,
            "alpha": float(alpha),
            "beta": float(beta),
        }
