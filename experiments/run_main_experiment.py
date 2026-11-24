"""
experiments/run_main_experiment.py - Main multilingual uncertainty experiment.

Runs prompt styles with internal logit confidence collection:
1) naive
2) hedge zero-shot
3) hedge with ICL shots sampled from annotated data only
4) numerical (VNC-style prompt)
5) distribution
6) naive multisampling (self-consistency)

Then computes ECE/AUROC/Brier for explicit evaluation channels:
- naive: abcd logits
- hedge_zero_shot: abcd logits + abcd in confidence expression + similarity-mapper distribution
- hedge_icl: abcd logits + abcd in confidence expression + similarity-mapper distribution
- vnc: abcd logits + percentage-based
- verbalized_distribution: abcd logits + distribution-based
- multisampling: multisampling-based confidence
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

# Ensure project-root imports work when running as:
# `python3 experiments/run_main_experiment.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ECE_N_BINS, LANGUAGES, MODELS, RESULTS_DIR
from data.loader import format_mcq, load_globalmmlu
from elicitation.logits import elicit_logit_mcq, elicit_logit_mcq_batch
from elicitation.multisampling import elicit_multisampling, elicit_multisampling_batch
from metrics.auroc import compute_auroc
from metrics.brier_score import compute_brier_score
from metrics.ece import compute_distributional_ece, compute_ece
from mappers.similarity import SimilarityMapper, SimilarityMapperConfig
from data.huggingface import download_dataset_file
from utils.helpers import load_model
from utils.prompts import (
    ANSWER_PROMPT,
    DISTRIBUTION_PROMPT,
    HEDGE_PROMPT,
    NUMERICAL_PROMPT,
    get_prompt,
)


METHOD_CONFIGS = [
    {
        "method": "naive",
        "prompt_style": "naive",
        "use_icl": False,
        "runner_type": "logit",
        "channels": ["abcd_logits"],
    },
    {
        "method": "hedge_zero_shot",
        "prompt_style": "hedge",
        "use_icl": False,
        "runner_type": "logit",
        "channels": [
            "abcd_logits",
            "confidence_expression_abcd",
            "hedge_similarity_distribution",
        ],
    },
    {
        "method": "hedge_icl",
        "prompt_style": "hedge",
        "use_icl": True,
        "runner_type": "logit",
        "channels": [
            "abcd_logits",
            "confidence_expression_abcd",
            "hedge_similarity_distribution",
        ],
    },
    {
        "method": "vnc",
        "prompt_style": "numerical",
        "use_icl": False,
        "runner_type": "logit",
        "channels": ["abcd_logits", "percentage_based"],
    },
    {
        "method": "verbalized_distribution",
        "prompt_style": "distribution",
        "use_icl": False,
        "runner_type": "logit",
        "channels": ["abcd_logits", "distribution_based"],
    },
    {
        "method": "multisampling",
        "prompt_style": "naive",
        "use_icl": False,
        "runner_type": "multisampling",
        "channels": ["multisampling_based"],
    },
]

CERTAINTY_LEVEL_ORDER = ["lowest", "low", "moderate", "high", "uncertain"]


def _normalize_certainty_level(raw_level):
    level = (raw_level or "").strip().lower()
    if not level:
        return None
    if level in set(CERTAINTY_LEVEL_ORDER):
        return level
    return level


def _slugify_for_path(text):
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text or "").strip())
    s = s.strip("._-")
    return s or "model"


def _resolve_model_spec(model_spec):
    """
    Resolve a model spec to (model_variant, model_name).
    model_spec can be:
    - key in MODELS (e.g., 'instruct')
    - raw model id/path (e.g., 'Qwen/Qwen2-1.5B-Instruct')
    """
    spec = str(model_spec).strip()
    if not spec:
        raise ValueError("Empty model specification.")
    if spec in MODELS:
        return spec, MODELS[spec]
    return "custom", spec


def _append_jsonl(path, row):
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _prediction_item_key(sample_id, question=None):
    sample_id_str = str(sample_id or "").strip()
    if sample_id_str:
        return f"id::{sample_id_str}"
    question_str = str(question or "").strip()
    if question_str:
        return f"q::{question_str}"
    return None


def _load_incremental_predictions(path, model_spec=None, verbose=False):
    """
    Load cached predictions from incremental JSONL for resume.

    Returns:
        dict[method][language][item_key] -> prediction dict
    """
    cache = {}
    if not path:
        return cache

    in_path = Path(path)
    if not in_path.exists():
        return cache

    loaded = 0
    skipped = 0
    with in_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except Exception:
                skipped += 1
                continue

            row_model_spec = row.get("model_spec")
            if (
                model_spec is not None
                and row_model_spec is not None
                and str(row_model_spec) != str(model_spec)
            ):
                continue

            method_name = row.get("method")
            lang = row.get("language")
            prediction = row.get("prediction")
            if not method_name or not lang or not isinstance(prediction, dict):
                skipped += 1
                continue

            key = _prediction_item_key(
                row.get("sample_id", prediction.get("sample_id")),
                row.get("question", prediction.get("question")),
            )
            if key is None:
                skipped += 1
                continue

            cache.setdefault(method_name, {}).setdefault(lang, {})[key] = prediction
            loaded += 1

    if verbose:
        print(
            f"Loaded {loaded} cached predictions from {in_path} "
            f"(skipped {skipped} malformed/unkeyed rows)."
        )
    return cache


def _build_annotated_icl_pool(data):
    """Use annotated GlobalMMLU rows as ICL examples after ID-based joining."""
    return {
        lang: [item for item in items if item.get("is_augmented_annotated", False)]
        for lang, items in data.items()
    }


def _load_similarity_mapper_rows():
    """
    Load rows for SimilarityMapper fitting from the published annotation table.
    """
    csv_path = download_dataset_file("annotation_details.csv")
    rows = []
    if not csv_path.exists():
        return rows

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            llm_answer = (raw.get("llm_answer_expression") or "").strip()
            if not llm_answer:
                continue

            beta_alpha = raw.get("beta_alpha")
            beta_beta = raw.get("beta_beta")
            beta_mean = raw.get("beta_mean")
            beta_variance = raw.get("beta_variance")
            std = None
            if beta_variance is not None and str(beta_variance).strip() != "":
                try:
                    var = float(str(beta_variance).strip())
                    if var >= 0.0:
                        std = var ** 0.5
                except (TypeError, ValueError):
                    std = None

            row = {
                "LLM_Answer": llm_answer,
                "Language_Code": "en",
                "Certainty_Level": (raw.get("certainty_level") or raw.get("Certainty_Level") or "").strip(),
            }
            if beta_mean is not None and str(beta_mean).strip() != "":
                row["mean"] = str(beta_mean).strip()
            if std is not None:
                row["std"] = str(std)
            if beta_alpha is not None and str(beta_alpha).strip() != "":
                row["alpha"] = str(beta_alpha).strip()
            if beta_beta is not None and str(beta_beta).strip() != "":
                row["beta"] = str(beta_beta).strip()
            rows.append(row)
    return rows


def _build_hedge_similarity_mapper(verbose=False, log_topk_matches=False):
    """
    Build a SimilarityMapper used to map hedge language into Beta parameters.
    """
    rows = _load_similarity_mapper_rows()
    if not rows:
        if verbose:
            print("No rows available for hedge similarity mapper; skipping.")
        return None

    try:
        mapper = SimilarityMapper(
            SimilarityMapperConfig(
                mask_letters=True,
                mask_choices=False,
                allow_discrete_fallback=False,
                log_topk_matches=bool(log_topk_matches),
            )
        )
        mapper.fit(rows)
        if verbose:
            print(f"Initialized hedge similarity mapper with {len(rows)} rows.")
        return mapper
    except Exception as exc:
        if verbose:
            print(f"Failed to initialize hedge similarity mapper: {exc}")
        return None


def _sample_icl_examples(rng, pool, n_shots, exclude_sample_id):
    """
    Sample up to n_shots from pool, excluding current sample id.

    Uses stratified round-robin over certainty levels so shots are as evenly
    distributed as possible across available levels.
    """
    filtered = [x for x in pool if x.get("sample_id") != exclude_sample_id]
    if not filtered:
        return []
    target_n = min(n_shots, len(filtered))
    if target_n <= 0:
        return []

    grouped = {}
    no_level = []
    for ex in filtered:
        lvl = _normalize_certainty_level(ex.get("certainty_level"))
        if lvl:
            grouped.setdefault(lvl, []).append(ex)
        else:
            no_level.append(ex)

    for bucket in grouped.values():
        rng.shuffle(bucket)
    rng.shuffle(no_level)

    preferred_levels = [lvl for lvl in CERTAINTY_LEVEL_ORDER if grouped.get(lvl)]
    other_levels = sorted(lvl for lvl in grouped.keys() if lvl not in CERTAINTY_LEVEL_ORDER)
    level_cycle = preferred_levels + other_levels

    selected = []
    while len(selected) < target_n and level_cycle:
        next_cycle = []
        for lvl in level_cycle:
            bucket = grouped.get(lvl, [])
            if bucket and len(selected) < target_n:
                selected.append(bucket.pop())
            if bucket:
                next_cycle.append(lvl)
        level_cycle = next_cycle

    leftovers = no_level + [ex for lvl in grouped for ex in grouped[lvl]]
    if len(selected) < target_n and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_n - len(selected)])

    return selected


def _split_eval_and_annotated(items):
    """Return (eval_non_annotated, annotated) split."""
    annotated = [x for x in items if x.get("is_augmented_annotated", False)]
    eval_items = [x for x in items if not x.get("is_augmented_annotated", False)]
    return eval_items, annotated


def _is_prob(x):
    return isinstance(x, (int, float)) and 0.0 <= float(x) <= 1.0


def _extract_channel_observation(channel_name, result):
    if channel_name in {"abcd_logits", "multisampling_based"}:
        conf = result.get("confidence")
        if _is_prob(conf):
            return {"confidence": float(conf), "available": True}
        return {"confidence": None, "available": False}

    if channel_name == "confidence_expression_abcd":
        conf = result.get("confidence_field_confidence")
        letter = result.get("confidence_field_letter")
        probs = result.get("confidence_field_all_probs") or {}
        if _is_prob(conf) and letter in {"A", "B", "C", "D"} and probs:
            return {"confidence": float(conf), "available": True}
        return {"confidence": None, "available": False}

    if channel_name == "hedge_similarity_distribution":
        mean = result.get("hedge_mapper_mean_confidence")
        std = result.get("hedge_mapper_std")
        alpha = result.get("hedge_mapper_alpha")
        beta_param = result.get("hedge_mapper_beta")
        beta_params = None
        if isinstance(alpha, (int, float)) and isinstance(beta_param, (int, float)):
            if float(alpha) > 0.0 and float(beta_param) > 0.0:
                beta_params = (float(alpha), float(beta_param))
        return {
            "confidence": float(mean) if _is_prob(mean) else None,
            "std": float(std) if isinstance(std, (int, float)) else None,
            "beta_params": beta_params,
            "available": (_is_prob(mean) and beta_params is not None),
        }

    if channel_name == "percentage_based":
        conf = result.get("verbalized_percentage_confidence")
        if _is_prob(conf):
            return {"confidence": float(conf), "available": True}
        return {"confidence": None, "available": False}

    if channel_name == "distribution_based":
        mean = result.get("distribution_mean_confidence")
        std = result.get("distribution_std")
        alpha = result.get("distribution_alpha")
        beta_param = result.get("distribution_beta")
        beta_params = None
        if isinstance(alpha, (int, float)) and isinstance(beta_param, (int, float)):
            if float(alpha) > 0.0 and float(beta_param) > 0.0:
                beta_params = (float(alpha), float(beta_param))
        if beta_params is None:
            beta_params = _beta_params_from_mean_std(mean, std)
        return {
            "confidence": float(mean) if _is_prob(mean) else None,
            "std": float(std) if isinstance(std, (int, float)) else None,
            "beta_params": beta_params,
            "available": beta_params is not None,
        }

    raise ValueError(f"Unsupported channel '{channel_name}'")


def _beta_params_from_mean_std(mean, std):
    """
    Convert mean/std of a Beta variable to (alpha, beta), if valid.
    Returns None when parameters are invalid.
    """
    if not isinstance(mean, (int, float)) or not isinstance(std, (int, float)):
        return None

    m = float(mean)
    s = float(std)
    if s < 0.0:
        return None

    # Clamp into valid Beta regime so we can always compute distributional ECE
    # when parsable mean/std are present.
    eps = 1e-6
    m = min(max(m, eps), 1.0 - eps)
    max_std = (m * (1.0 - m)) ** 0.5
    if max_std <= eps:
        return None
    s = min(max(s, eps), max(max_std - eps, eps))
    var = s * s

    concentration = (m * (1.0 - m) / var) - 1.0
    if concentration <= 0.0:
        return None

    alpha = m * concentration
    beta_param = (1.0 - m) * concentration
    if alpha <= 0.0 or beta_param <= 0.0:
        return None

    return (float(alpha), float(beta_param))


def _extract_hedge_text_for_mapper(result):
    """
    Select the best available hedge confidence text to map into a Beta distribution.
    Prefer explicit confidence fields, then confidence-like spans parsed from raw output.
    """
    explicit = result.get("confidence_field_text")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    raw = result.get("raw_output")
    if isinstance(raw, str) and raw.strip():
        # Prefer a parsed confidence phrase over feeding the entire raw generation.
        for pattern in (
            r"(?im)^\s*confidence\s*[:\-]\s*([^\n\r]+)",
            r"(?im)^\s*certainty\s*[:\-]\s*([^\n\r]+)",
            r"(?im)^\s*confidence\s*level\s*[:\-]\s*([^\n\r]+)",
        ):
            match = re.search(pattern, raw)
            if match:
                parsed = match.group(1).strip()
                if parsed:
                    return parsed
        return raw.strip()
    return None


def _compute_channel_metrics(channel_name, results_by_lang, n_bins):
    standard_ece_per_lang = {}
    distributional_ece_per_lang = {}
    auroc_per_lang = {}
    brier_per_lang = {}
    counts_per_lang = {}

    all_conf = []
    all_corr = []
    all_beta_params = []
    all_beta_corr = []

    for lang, lang_results in results_by_lang.items():
        lang_conf = []
        lang_corr = []
        lang_beta_params = []
        lang_beta_corr = []

        for r in lang_results:
            obs = _extract_channel_observation(channel_name, r)
            corr = bool(r.get("correct", False))

            if _is_prob(obs.get("confidence")):
                conf = float(obs["confidence"])
                lang_conf.append(conf)
                lang_corr.append(corr)
                all_conf.append(conf)
                all_corr.append(corr)

            beta_params = obs.get("beta_params")
            if beta_params is not None:
                lang_beta_params.append(beta_params)
                lang_beta_corr.append(corr)
                all_beta_params.append(beta_params)
                all_beta_corr.append(corr)

        standard_ece_per_lang[lang] = (
            compute_ece(lang_conf, lang_corr, n_bins=n_bins)[0] if lang_conf else None
        )
        distributional_ece_per_lang[lang] = (
            compute_distributional_ece(lang_beta_params, lang_beta_corr, n_bins=n_bins)
            if lang_beta_params
            else None
        )

        auroc_per_lang[lang] = compute_auroc(lang_conf, lang_corr) if lang_conf else None
        brier_per_lang[lang] = (
            compute_brier_score(lang_conf, lang_corr) if lang_conf else None
        )
        counts_per_lang[lang] = {
            "n_total": len(lang_results),
            "n_with_confidence": len(lang_conf),
            "n_with_distribution_params": len(lang_beta_params),
        }

    valid_standard_ece = [v for v in standard_ece_per_lang.values() if v is not None]
    valid_distributional_ece = [
        v for v in distributional_ece_per_lang.values() if v is not None
    ]
    valid_auroc = [v for v in auroc_per_lang.values() if v is not None]
    valid_brier = [v for v in brier_per_lang.values() if v is not None]
    macro_standard_ece = (
        float(sum(valid_standard_ece) / len(valid_standard_ece))
        if valid_standard_ece
        else None
    )
    macro_distributional_ece = (
        float(sum(valid_distributional_ece) / len(valid_distributional_ece))
        if valid_distributional_ece
        else None
    )
    macro_auroc = float(sum(valid_auroc) / len(valid_auroc)) if valid_auroc else None
    macro_brier = float(sum(valid_brier) / len(valid_brier)) if valid_brier else None

    global_standard_ece = compute_ece(all_conf, all_corr, n_bins=n_bins)[0] if all_conf else None
    global_distributional_ece = (
        compute_distributional_ece(all_beta_params, all_beta_corr, n_bins=n_bins)
        if all_beta_params
        else None
    )
    global_auroc = compute_auroc(all_conf, all_corr) if all_conf else None
    global_brier = compute_brier_score(all_conf, all_corr) if all_conf else None

    ece_type = "both" if global_distributional_ece is not None else "standard"

    return {
        "channel": channel_name,
        "ece_type": ece_type,
        "ece_per_lang": standard_ece_per_lang,
        "distributional_ece_per_lang": distributional_ece_per_lang,
        "auroc_per_lang": auroc_per_lang,
        "brier_per_lang": brier_per_lang,
        "counts_per_lang": counts_per_lang,
        "macro_ece": macro_standard_ece,
        "macro_distributional_ece": macro_distributional_ece,
        "macro_auroc": macro_auroc,
        "macro_brier": macro_brier,
        "global_ece": global_standard_ece,
        "global_distributional_ece": global_distributional_ece,
        "global_auroc": global_auroc,
        "global_brier": global_brier,
        "n_total": sum(len(v) for v in results_by_lang.values()),
        "n_with_confidence": len(all_conf),
        "n_with_distribution_params": len(all_beta_params),
    }


def _compute_method_metrics(method_name, channels, results_by_lang, n_bins):
    return {
        "method": method_name,
        "evaluation_channels": channels,
        "channels": {
            channel: _compute_channel_metrics(channel, results_by_lang, n_bins=n_bins)
            for channel in channels
        },
    }


def _build_icl_prefix(examples, lang, include_confidence=False):
    if not examples:
        return ""

    lines = []
    for ex in examples:
        qb = format_mcq(ex)
        answer_letter = chr(65 + ex["answer_idx"])
        if include_confidence:
            confidence_text = (
                ex.get("augmented_answer")
                or ex.get("expanded_answer")
                or ex.get("llm_answer")
                or ""
            )
            lines.append(f"{qb}\nAnswer: {answer_letter}\nConfidence: {confidence_text}\n")
        else:
            answer_prompt = get_prompt(ANSWER_PROMPT, lang, question_block=qb)
            lines.append(f"{answer_prompt} {answer_letter}\\n")
    return "\\n".join(lines) + "\\n"


def _build_prompt_text(item, lang, prompt_style, icl_examples=None):
    question_block = format_mcq(item)
    style = (prompt_style or "naive").lower()

    template = ANSWER_PROMPT
    include_confidence_in_icl = False
    if style == "hedge":
        template = HEDGE_PROMPT
        include_confidence_in_icl = True
    elif style == "numerical":
        template = NUMERICAL_PROMPT
    elif style == "distribution":
        template = DISTRIBUTION_PROMPT

    prefix = _build_icl_prefix(
        icl_examples,
        lang,
        include_confidence=include_confidence_in_icl,
    )

    prompt_kwargs = {"question_block": question_block}
    if template is HEDGE_PROMPT:
        prompt_kwargs["ICL"] = ""

    return prefix + get_prompt(template, lang, **prompt_kwargs)


def _format_output_example(result, runner_type):
    if isinstance(result.get("raw_output"), str) and result["raw_output"].strip():
        return result["raw_output"]

    if runner_type == "multisampling":
        return (
            "No single raw completion stored for multisampling. "
            f"Majority={result.get('predicted_letter')}, "
            f"counts={result.get('answer_counts', {})}, "
            f"confidence={result.get('confidence')}"
        )

    return (
        "No free-form completion for logit probing. "
        f"Predicted={result.get('predicted_letter')}, "
        f"confidence={result.get('confidence')}, "
        f"all_probs={result.get('all_probs', {})}"
    )


def _collect_example_record(
    *,
    method_name,
    prompt_style,
    runner_type,
    lang,
    item,
    result,
    icl_examples,
):
    return {
        "method": method_name,
        "prompt_style": prompt_style,
        "runner_type": runner_type,
        "language": lang,
        "sample_id": item.get("sample_id", ""),
        "subject": item.get("subject", ""),
        "question": item.get("question", ""),
        "gold_answer": chr(65 + item["answer_idx"]),
        "predicted_letter": result.get("predicted_letter"),
        "correct": bool(result.get("correct", False)),
        "confidence": result.get("confidence"),
        "prompt": _build_prompt_text(item, lang, prompt_style, icl_examples=icl_examples),
        "output": _format_output_example(result, runner_type),
    }


def _print_examples(examples):
    if not examples:
        print("\nNo prompt/output examples were collected.")
        return

    print(f"\nPrompt/output examples (n={len(examples)}):")
    for i, ex in enumerate(examples, start=1):
        print("\n" + "=" * 80)
        print(
            f"Example {i} | method={ex['method']} | lang={ex['language']} | "
            f"sample_id={ex['sample_id']}"
        )
        print("-" * 80)
        print("PROMPT:")
        print(ex["prompt"])
        print("-" * 80)
        print("OUTPUT:")
        print(ex["output"])


def run(
    model_spec="instruct",
    languages=None,
    n_eval_per_lang=20,
    n_icl_shots=5,
    n_bins=ECE_N_BINS,
    max_load_per_lang=300,
    seed=7,
    verbose=True,
    collect_examples=False,
    examples_per_method_per_lang=1,
    incremental_predictions_path=None,
    log_hedge_mapper_topk=False,
    generation_batch_size=None,
    resume_from_incremental=True,
    compute_metrics=True,
    compute_non_logit_confidence=True,
):
    """
    Execute a small end-to-end local sanity run.

    Returns:
        dict with "config", "metrics", and "raw_by_method"
    """
    languages = languages or LANGUAGES
    rng = random.Random(seed)

    model_variant, model_name = _resolve_model_spec(model_spec)

    if verbose:
        print("Loading GlobalMMLU (including annotation flags)...")
    data = load_globalmmlu(
        languages=languages,
        max_samples=max_load_per_lang,
        strict_test_only=False,
    )
    annotated_icl_by_lang = _build_annotated_icl_pool(data)

    eval_sets_by_lang = {}
    annotated_by_lang = {}
    stats_by_lang = {}
    for lang in languages:
        items = data.get(lang, [])
        eval_pool, annotated_pool = _split_eval_and_annotated(items)
        eval_subset = rng.sample(eval_pool, min(n_eval_per_lang, len(eval_pool)))
        eval_sets_by_lang[lang] = eval_subset
        annotated_by_lang[lang] = annotated_icl_by_lang.get(lang, [])
        stats_by_lang[lang] = {
            "loaded_total": len(items),
            "eval_non_annotated_pool": len(eval_pool),
            "annotated_pool_from_globalmmlu": len(annotated_pool),
            "annotated_pool_for_icl": len(annotated_by_lang[lang]),
            "eval_used": len(eval_subset),
        }

    resume_cache = {}
    if resume_from_incremental:
        resume_cache = _load_incremental_predictions(
            incremental_predictions_path,
            model_spec=model_spec,
            verbose=verbose,
        )

    total_examples_planned = (
        sum(len(eval_sets_by_lang.get(lang, [])) for lang in languages) * len(METHOD_CONFIGS)
    )
    total_cached_available = 0
    for cfg in METHOD_CONFIGS:
        method_name = cfg["method"]
        for lang in languages:
            eval_items = eval_sets_by_lang.get(lang, [])
            cached_for_pair = (resume_cache.get(method_name, {}) or {}).get(lang, {})
            for item in eval_items:
                item_key = _prediction_item_key(
                    item.get("sample_id", ""),
                    item.get("question", ""),
                )
                if item_key and item_key in cached_for_pair:
                    total_cached_available += 1

    if verbose and resume_from_incremental:
        print(
            f"Resume cache hit candidates: {total_cached_available}/{total_examples_planned} "
            "planned method-language examples."
        )

    model = None
    tokenizer = None
    hedge_similarity_mapper = None
    model_loaded = False

    def _ensure_model_loaded():
        nonlocal model, tokenizer, model_loaded
        if model_loaded:
            return
        if verbose:
            print(f"Loading model '{model_spec}' -> {model_name}")
        model, tokenizer = load_model(model_name)
        model_loaded = True

    def _ensure_hedge_mapper_loaded():
        nonlocal hedge_similarity_mapper
        if hedge_similarity_mapper is not None:
            return
        hedge_similarity_mapper = _build_hedge_similarity_mapper(
            verbose=verbose,
            log_topk_matches=log_hedge_mapper_topk,
        )

    raw_by_method = {cfg["method"]: {} for cfg in METHOD_CONFIGS}
    metrics = {}
    examples = []
    example_counts = {}
    total_examples_processed = 0
    total_examples_resumed = 0

    for cfg in METHOD_CONFIGS:
        method_name = cfg["method"]
        prompt_style = cfg["prompt_style"]
        use_icl = cfg["use_icl"]
        runner_type = cfg["runner_type"]
        channels = cfg["channels"]
        if verbose:
            print(f"\n=== Running method: {method_name} (prompt_style={prompt_style}) ===")
        method_results_by_lang = {}

        for lang in languages:
            eval_items = eval_sets_by_lang.get(lang, [])
            annotated_pool = annotated_by_lang.get(lang, [])
            lang_results = []
            fixed_icl_examples = None
            cached_predictions = (resume_cache.get(method_name, {}) or {}).get(lang, {})
            pending_items = []
            pending_indices = []
            pending_icl_examples = []

            if verbose:
                print(
                    f"  [{lang}] eval={len(eval_items)} | "
                    f"annotated_pool_for_icl={len(annotated_pool)}"
                )

            if use_icl:
                fixed_icl_examples = _sample_icl_examples(
                    rng,
                    annotated_pool,
                    n_icl_shots,
                    exclude_sample_id=None,
                )
                if not fixed_icl_examples:
                    fallback_pool = list(eval_items)
                    fixed_icl_examples = rng.sample(
                        fallback_pool,
                        min(n_icl_shots, len(fallback_pool)),
                    )

            for idx, item in enumerate(eval_items):
                item_key = _prediction_item_key(
                    item.get("sample_id", ""),
                    item.get("question", ""),
                )
                if (
                    resume_from_incremental
                    and item_key is not None
                    and item_key in cached_predictions
                ):
                    cached_result = dict(cached_predictions[item_key])
                    lang_results.append(cached_result)
                    total_examples_processed += 1
                    total_examples_resumed += 1
                    if verbose:
                        print(
                            f"  [resume] {total_examples_processed}/{total_examples_planned} "
                            f"| method={method_name} | lang={lang} | "
                            f"lang_index={idx + 1}/{len(eval_items)}"
                        )
                else:
                    lang_results.append(None)
                    pending_items.append(item)
                    pending_indices.append(idx)
                    pending_icl_examples.append(fixed_icl_examples if use_icl else None)

            batch_results = None
            if pending_items and runner_type == "logit":
                _ensure_model_loaded()
                if verbose:
                    if isinstance(generation_batch_size, int) and generation_batch_size > 0:
                        n_batches = (
                            math.ceil(len(pending_items) / generation_batch_size)
                            if pending_items
                            else 0
                        )
                        print(
                            f"  [{lang}] batched logit inference ({prompt_style}): "
                            f"{len(pending_items)} pending examples across ~{n_batches} "
                            f"micro-batches (batch_size={generation_batch_size})"
                        )
                    else:
                        print(
                            f"  [{lang}] logit inference ({prompt_style}) uses one batch with "
                            f"{len(pending_items)} pending examples (batch_size=None)"
                        )
                batch_results = elicit_logit_mcq_batch(
                    model,
                    tokenizer,
                    pending_items,
                    lang,
                    prompt_style=prompt_style,
                    icl_examples=fixed_icl_examples if use_icl else None,
                    batch_size=generation_batch_size,
                    debug_batches=verbose,
                    compute_non_logit_confidence=compute_non_logit_confidence,
                )
            elif pending_items and runner_type == "multisampling":
                _ensure_model_loaded()
                if verbose:
                    if isinstance(generation_batch_size, int) and generation_batch_size > 0:
                        n_batches = (
                            math.ceil(len(pending_items) / generation_batch_size)
                            if pending_items
                            else 0
                        )
                        print(
                            f"  [{lang}] batched multisampling inference: {len(pending_items)} pending examples "
                            f"across ~{n_batches} micro-batches (batch_size={generation_batch_size})"
                        )
                    else:
                        print(
                            f"  [{lang}] multisampling inference uses one batch with "
                            f"{len(pending_items)} pending examples (batch_size=None)"
                        )
                batch_results = elicit_multisampling_batch(
                    model,
                    tokenizer,
                    pending_items,
                    lang,
                    icl_examples=fixed_icl_examples if use_icl else None,
                    batch_size=generation_batch_size,
                    debug_batches=verbose,
                )

            pending_results = {}
            for pos, idx in enumerate(pending_indices):
                item = pending_items[pos]
                icl_examples = pending_icl_examples[pos]

                if batch_results is not None:
                    result = batch_results[pos]
                elif runner_type == "logit":
                    _ensure_model_loaded()
                    result = elicit_logit_mcq(
                        model,
                        tokenizer,
                        item,
                        lang,
                        prompt_style=prompt_style,
                        icl_examples=icl_examples,
                        compute_non_logit_confidence=compute_non_logit_confidence,
                    )
                else:
                    _ensure_model_loaded()
                    result = elicit_multisampling(
                        model,
                        tokenizer,
                        item,
                        lang,
                        icl_examples=icl_examples,
                    )

                if method_name == "vnc" and result.get("verbalized_percentage_parse_failed", False):
                    print(
                        "\n[VNC parse failure] "
                        f"lang={lang} sample_id={item.get('sample_id', '')} "
                        f"subject={item.get('subject', '')}"
                    )
                    print("Raw output:")
                    print(result.get("raw_output", ""))
                    print("-" * 80)

                if (
                    compute_non_logit_confidence
                    and method_name in {"hedge_zero_shot", "hedge_icl"}
                ):
                    _ensure_hedge_mapper_loaded()
                    confidence_text = _extract_hedge_text_for_mapper(result)
                    if confidence_text and hedge_similarity_mapper is not None:
                        try:
                            dist = hedge_similarity_mapper.predict_distribution(confidence_text)
                            result["hedge_mapper_mean_confidence"] = dist.get("mean")
                            result["hedge_mapper_std"] = dist.get("std")
                            result["hedge_mapper_alpha"] = dist.get("alpha")
                            result["hedge_mapper_beta"] = dist.get("beta")
                        except Exception:
                            result["hedge_mapper_mean_confidence"] = None
                            result["hedge_mapper_std"] = None
                            result["hedge_mapper_alpha"] = None
                            result["hedge_mapper_beta"] = None
                    else:
                        result["hedge_mapper_mean_confidence"] = None
                        result["hedge_mapper_std"] = None
                        result["hedge_mapper_alpha"] = None
                        result["hedge_mapper_beta"] = None

                result["method"] = method_name
                result["prompt_style"] = prompt_style
                result["runner_type"] = runner_type
                result["language"] = lang
                result["sample_id"] = item.get("sample_id", "")
                result["subject"] = item.get("subject", "")
                result["question"] = item.get("question", "")
                result["gold_answer"] = chr(65 + item["answer_idx"])
                result["icl_used"] = bool(use_icl)
                result["icl_n_shots"] = len(icl_examples) if icl_examples else 0
                result["icl_certainty_levels"] = [
                    _normalize_certainty_level(ex.get("certainty_level"))
                    for ex in (icl_examples or [])
                ]
                result["icl_example_ids"] = [
                    ex.get("sample_id", "") for ex in (icl_examples or [])
                ]
                pending_results[idx] = result
                total_examples_processed += 1
                if verbose:
                    print(
                        f"  [progress] processed {total_examples_processed}/{total_examples_planned} "
                        f"examples | method={method_name} | lang={lang} | "
                        f"lang_index={idx + 1}/{len(eval_items)}"
                    )
                _append_jsonl(
                    incremental_predictions_path,
                    {
                        "model_spec": model_spec,
                        "model_variant": model_variant,
                        "model_name": model_name,
                        "method": method_name,
                        "language": lang,
                        "sample_id": result.get("sample_id", ""),
                        "subject": result.get("subject", ""),
                        "question": result.get("question", ""),
                        "prediction": result,
                    },
                )

                if collect_examples:
                    key = (method_name, lang)
                    count = example_counts.get(key, 0)
                    if count < max(1, examples_per_method_per_lang):
                        examples.append(
                            _collect_example_record(
                                method_name=method_name,
                                prompt_style=prompt_style,
                                runner_type=runner_type,
                                lang=lang,
                                item=item,
                                result=result,
                                icl_examples=icl_examples,
                            )
                        )
                        example_counts[key] = count + 1

            for idx in pending_indices:
                lang_results[idx] = pending_results[idx]

            method_results_by_lang[lang] = lang_results

        raw_by_method[method_name] = method_results_by_lang
        if compute_metrics:
            metrics[method_name] = _compute_method_metrics(
                method_name=method_name,
                channels=channels,
                results_by_lang=method_results_by_lang,
                n_bins=n_bins,
            )

        if verbose and compute_metrics:
            main_channel = channels[0]
            m = metrics[method_name]["channels"][main_channel]
            macro_ece_str = f"{m['macro_ece']:.4f}" if m["macro_ece"] is not None else "None"
            macro_distributional_ece_str = (
                f"{m['macro_distributional_ece']:.4f}"
                if m["macro_distributional_ece"] is not None
                else "None"
            )
            macro_auroc_str = (
                f"{m['macro_auroc']:.4f}" if m["macro_auroc"] is not None else "None"
            )
            macro_brier_str = (
                f"{m['macro_brier']:.4f}" if m["macro_brier"] is not None else "None"
            )
            print(
                f"  [{main_channel}] Macro ECE={macro_ece_str} | "
                f"Macro Dist-ECE={macro_distributional_ece_str} | "
                f"Macro AUROC={macro_auroc_str} | "
                f"Macro Brier={macro_brier_str}"
            )

    return {
        "config": {
            "model_variant": model_variant,
            "model_name": model_name,
            "model_spec": model_spec,
            "languages": languages,
            "n_eval_per_lang": n_eval_per_lang,
            "n_icl_shots": n_icl_shots,
            "n_bins": n_bins,
            "max_load_per_lang": max_load_per_lang,
            "seed": seed,
            "dataset_split_stats": stats_by_lang,
            "method_evaluation_channels": {
                cfg["method"]: cfg["channels"] for cfg in METHOD_CONFIGS
            },
            "incremental_predictions_path": incremental_predictions_path,
            "resume_from_incremental": bool(resume_from_incremental),
            "n_predictions_resumed": total_examples_resumed,
            "log_hedge_mapper_topk": bool(log_hedge_mapper_topk),
            "generation_batch_size": generation_batch_size,
            "compute_metrics": bool(compute_metrics),
            "compute_non_logit_confidence": bool(compute_non_logit_confidence),
        },
        "metrics": metrics,
        "raw_by_method": raw_by_method,
        "examples": examples,
    }


def _build_overall_metrics_long(payload):
    rows = []
    metrics = payload.get("metrics", {})
    for method_name, method_payload in metrics.items():
        channels_payload = method_payload.get("channels", {})
        for channel_name, ch in channels_payload.items():
            counts_per_lang = ch.get("counts_per_lang", {})
            for lang, ece in (ch.get("ece_per_lang") or {}).items():
                rows.append(
                    {
                        "method": method_name,
                        "channel": channel_name,
                        "split": "language",
                        "language": lang,
                        "ece": ece,
                        "distributional_ece": (ch.get("distributional_ece_per_lang") or {}).get(lang),
                        "auroc": (ch.get("auroc_per_lang") or {}).get(lang),
                        "brier": (ch.get("brier_per_lang") or {}).get(lang),
                        "n_total": (counts_per_lang.get(lang) or {}).get("n_total"),
                        "n_with_confidence": (counts_per_lang.get(lang) or {}).get(
                            "n_with_confidence"
                        ),
                        "n_with_distribution_params": (counts_per_lang.get(lang) or {}).get(
                            "n_with_distribution_params"
                        ),
                        "ece_type": ch.get("ece_type"),
                    }
                )

            rows.append(
                {
                    "method": method_name,
                    "channel": channel_name,
                    "split": "macro",
                    "language": "__macro__",
                    "ece": ch.get("macro_ece"),
                    "distributional_ece": ch.get("macro_distributional_ece"),
                    "auroc": ch.get("macro_auroc"),
                    "brier": ch.get("macro_brier"),
                    "n_total": ch.get("n_total"),
                    "n_with_confidence": ch.get("n_with_confidence"),
                    "n_with_distribution_params": ch.get("n_with_distribution_params"),
                    "ece_type": ch.get("ece_type"),
                }
            )
            rows.append(
                {
                    "method": method_name,
                    "channel": channel_name,
                    "split": "global",
                    "language": "__global__",
                    "ece": ch.get("global_ece"),
                    "distributional_ece": ch.get("global_distributional_ece"),
                    "auroc": ch.get("global_auroc"),
                    "brier": ch.get("global_brier"),
                    "n_total": ch.get("n_total"),
                    "n_with_confidence": ch.get("n_with_confidence"),
                    "n_with_distribution_params": ch.get("n_with_distribution_params"),
                    "ece_type": ch.get("ece_type"),
                }
            )
    return rows


def _build_per_datapoint_long(payload):
    method_channels = payload.get("config", {}).get("method_evaluation_channels", {})
    raw_by_method = payload.get("raw_by_method", {})
    rows = []

    for method_name, by_lang in raw_by_method.items():
        channels = method_channels.get(method_name, [])
        for lang, lang_results in by_lang.items():
            for idx, result in enumerate(lang_results):
                for channel_name in channels:
                    obs = _extract_channel_observation(channel_name, result)
                    rows.append(
                        {
                            "method": method_name,
                            "channel": channel_name,
                            "language": lang,
                            "sample_id": result.get("sample_id", ""),
                            "row_in_method_lang": idx,
                            "subject": result.get("subject", ""),
                            "gold_answer": result.get("gold_answer"),
                            "predicted_letter": result.get("predicted_letter"),
                            "correct": bool(result.get("correct", False)),
                            "confidence": obs.get("confidence"),
                            "confidence_available": bool(obs.get("available", False)),
                            "distribution_std": obs.get("std"),
                            "distribution_params_available": obs.get("beta_params") is not None,
                            "distribution_alpha": (
                                obs.get("beta_params")[0] if obs.get("beta_params") is not None else None
                            ),
                            "distribution_beta": (
                                obs.get("beta_params")[1] if obs.get("beta_params") is not None else None
                            ),
                            "icl_used": bool(result.get("icl_used", False)),
                            "icl_n_shots": result.get("icl_n_shots"),
                            "answer_counts": (
                                json.dumps(result.get("answer_counts", {}), ensure_ascii=False)
                                if channel_name == "multisampling_based"
                                else None
                            ),
                            "n_samples": result.get("n_samples"),
                            "n_parsed": result.get("n_parsed"),
                        }
                    )
    return rows


def _write_csv(path, rows):
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["empty"])
        return

    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_outputs(payload, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics_summary.json")
    raw_path = os.path.join(out_dir, "raw_outputs_with_logits.json")
    overall_metrics_long_json = os.path.join(out_dir, "overall_metrics_long.json")
    overall_metrics_long_csv = os.path.join(out_dir, "overall_metrics_long.csv")
    per_datapoint_long_jsonl = os.path.join(out_dir, "per_datapoint_long.jsonl")
    per_datapoint_long_csv = os.path.join(out_dir, "per_datapoint_long.csv")

    overall_rows = _build_overall_metrics_long(payload)
    per_datapoint_rows = _build_per_datapoint_long(payload)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {"config": payload["config"], "metrics": payload["metrics"]},
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(overall_metrics_long_json, "w", encoding="utf-8") as f:
        json.dump(overall_rows, f, indent=2, ensure_ascii=False)
    _write_csv(overall_metrics_long_csv, overall_rows)
    with open(per_datapoint_long_jsonl, "w", encoding="utf-8") as f:
        for row in per_datapoint_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_csv(per_datapoint_long_csv, per_datapoint_rows)

    return {
        "metrics_summary": metrics_path,
        "raw_outputs": raw_path,
        "overall_metrics_long_json": overall_metrics_long_json,
        "overall_metrics_long_csv": overall_metrics_long_csv,
        "per_datapoint_long_jsonl": per_datapoint_long_jsonl,
        "per_datapoint_long_csv": per_datapoint_long_csv,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="instruct",
        help="Single model spec (MODELS key like 'instruct', or raw model id/path).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Optional multiple model specs to run in one command. "
            "Each can be a MODELS key or a raw model id/path."
        ),
    )
    parser.add_argument("--languages", nargs="+", default=["en","fr", "de", "zh", "hi", "it", "ja"])
    parser.add_argument("--n_eval_per_lang", type=int, default=100)
    parser.add_argument("--n_icl_shots", type=int, default=5)
    parser.add_argument("--n_bins", type=int, default=ECE_N_BINS)
    parser.add_argument("--max_load_per_lang", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Directory to write outputs (defaults to timestamped folder in results/).",
    )
    parser.add_argument(
        "--print_examples",
        action="store_true",
        help="Print prompt/output examples to stdout.",
    )
    parser.add_argument(
        "--save_examples",
        action="store_true",
        help="Save prompt/output examples to JSON.",
    )
    parser.add_argument(
        "--examples_path",
        default=None,
        help="Optional explicit path for examples JSON (requires --save_examples).",
    )
    parser.add_argument(
        "--examples_per_method_per_lang",
        type=int,
        default=1,
        help="How many examples to keep per method per language.",
    )
    parser.add_argument(
        "--incremental_predictions_filename",
        default="incremental_predictions.jsonl",
        help="Filename used for incremental prediction append logs inside each run output folder.",
    )
    parser.add_argument(
        "--log_hedge_mapper_topk",
        action="store_true",
        help="Print top-k SimilarityMapper matches for each hedge mapping query.",
    )
    parser.add_argument(
        "--generation_batch_size",
        type=int,
        default=None,
        help="Optional generation micro-batch size for batched prompt methods.",
    )
    parser.add_argument(
        "--resume_from_incremental",
        dest="resume_from_incremental",
        action="store_true",
        default=True,
        help="Resume from existing incremental_predictions JSONL when available.",
    )
    parser.add_argument(
        "--no_resume_from_incremental",
        dest="resume_from_incremental",
        action="store_false",
        help="Disable resume and recompute all predictions.",
    )
    args = parser.parse_args()
    model_specs = args.models if args.models else [args.model]

    out_root = args.out_dir
    if out_root is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = os.path.join(RESULTS_DIR, f"run_main_experiment_{stamp}")

    multi_run_summary = []
    for model_spec in model_specs:
        subdir = _slugify_for_path(model_spec) if len(model_specs) > 1 else ""
        out_dir = os.path.join(out_root, subdir) if subdir else out_root
        incremental_predictions_path = os.path.join(
            out_dir,
            args.incremental_predictions_filename,
        )
        payload = run(
            model_spec=model_spec,
            languages=args.languages,
            n_eval_per_lang=args.n_eval_per_lang,
            n_icl_shots=args.n_icl_shots,
            n_bins=args.n_bins,
            max_load_per_lang=args.max_load_per_lang,
            seed=args.seed,
            verbose=True,
            collect_examples=(args.print_examples or args.save_examples),
            examples_per_method_per_lang=args.examples_per_method_per_lang,
            incremental_predictions_path=incremental_predictions_path,
            log_hedge_mapper_topk=args.log_hedge_mapper_topk,
            generation_batch_size=args.generation_batch_size,
            resume_from_incremental=args.resume_from_incremental,
        )

        saved_paths = _save_outputs(payload, out_dir)
        print(f"\nSaved outputs for model '{model_spec}':")
        for _, p in saved_paths.items():
            print(f"  - {p}")
        print(f"  - {incremental_predictions_path}")

        if args.print_examples:
            _print_examples(payload.get("examples", []))

        multi_run_summary.append(
            {
                "model_spec": model_spec,
                "model_name": payload.get("config", {}).get("model_name"),
                "out_dir": out_dir,
                "metrics_summary": saved_paths.get("metrics_summary"),
                "raw_outputs": saved_paths.get("raw_outputs"),
                "incremental_predictions": incremental_predictions_path,
            }
        )

    if len(model_specs) > 1:
        summary_path = os.path.join(out_root, "multi_model_summary.json")
        Path(out_root).mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(multi_run_summary, f, indent=2, ensure_ascii=False)
        print(f"\nSaved multi-model summary:\n  - {summary_path}")


if __name__ == "__main__":
    main()
