"""
experiments/experiments_evaluation.py

Evaluation-only runner for inference outputs.

Reads saved inference payloads (raw outputs) and computes the same metrics/table
artifacts as run_main_experiment, without re-running model inference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ECE_N_BINS
from experiments.run_main_experiment import (
    METHOD_CONFIGS,
    _build_hedge_similarity_mapper,
    _extract_hedge_text_for_mapper,
    _extract_channel_observation,
    _build_overall_metrics_long,
    _build_per_datapoint_long,
    _compute_method_metrics,
    _write_csv,
)
from mappers.evaluate_mappers import load_rows as load_mapper_rows
from mappers.similarity import SimilarityMapper, SimilarityMapperConfig
from metrics.auroc import compute_auroc
from metrics.brier_score import compute_brier_score
from metrics.ece import compute_distributional_ece, compute_ece
from utils.helpers import parse_alpha_beta, parse_mean_std, parse_percentage


def _load_payload(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError("Inference payload must be a JSON object.")
    if "raw_by_method" not in payload:
        raise ValueError("Inference payload is missing 'raw_by_method'.")
    if "config" not in payload:
        payload["config"] = {}
    return payload


def _default_method_channels():
    return {cfg["method"]: list(cfg["channels"]) for cfg in METHOD_CONFIGS}


def _extract_best_similarity_trial_config(tuning_summary_path: str, scope_name: Optional[str] = None):
    with open(tuning_summary_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    summary_csv_path = payload.get("csv_path")

    # Case A: top-level search_results.similarity
    top_similarity = (payload.get("search_results") or {}).get("similarity")
    if top_similarity and top_similarity.get("best_trial"):
        return {
            "trial_config": top_similarity["best_trial"]["trial_config"],
            "csv_path": summary_csv_path,
            "scope_name": None,
        }

    # Case B: scope-based tuning summary
    scopes = payload.get("scope_summaries") or []
    if not scopes:
        raise ValueError(
            "No similarity search results found in tuning summary. "
            "Expected top-level 'search_results.similarity' or 'scope_summaries'."
        )

    selected_scope = None
    if scope_name:
        for scope in scopes:
            if scope.get("scope_name") == scope_name:
                selected_scope = scope
                break
        if selected_scope is None:
            available = [s.get("scope_name") for s in scopes]
            raise ValueError(
                f"Scope '{scope_name}' not found in tuning summary. Available: {available}"
            )
    else:
        # Default to first scope when no explicit scope is provided.
        selected_scope = scopes[0]

    similarity = (selected_scope.get("search_results") or {}).get("similarity")
    if not similarity or not similarity.get("best_trial"):
        raise ValueError(
            f"Scope '{selected_scope.get('scope_name')}' does not contain "
            "'search_results.similarity.best_trial'."
        )
    return {
        "trial_config": similarity["best_trial"]["trial_config"],
        "csv_path": summary_csv_path,
        "scope_name": selected_scope.get("scope_name"),
    }


def _build_similarity_mapper_from_trial_config(trial_config, csv_path: Optional[str] = None):
    mapper = SimilarityMapper(SimilarityMapperConfig(**trial_config))
    rows = load_mapper_rows(csv_path) if csv_path else []
    if not rows:
        raise ValueError(
            "No mapper rows loaded for similarity mapper fitting. "
            f"csv_path={csv_path!r}"
        )
    mapper.fit(rows)
    return mapper


def _enrich_non_logit_confidence(
    raw_by_method,
    method_channels,
    hedge_mapper_override=None,
    overwrite_hedge_mapper=False,
):
    hedge_mapper = hedge_mapper_override

    for method_name, by_lang in raw_by_method.items():
        channels = set(method_channels.get(method_name) or [])
        needs_percentage = "percentage_based" in channels
        needs_distribution = "distribution_based" in channels
        needs_hedge_mapper = "hedge_similarity_distribution" in channels

        for _, lang_results in by_lang.items():
            for result in lang_results:
                raw = result.get("raw_output")

                if needs_percentage:
                    # Always reparse percentage confidence at evaluation time so parser
                    # fixes are reflected even when inference payloads already contain
                    # previously parsed values.
                    conf = parse_percentage(raw) if isinstance(raw, str) else None
                    result["verbalized_percentage_confidence"] = conf
                    result["verbalized_percentage_parse_failed"] = conf is None

                if needs_distribution:
                    has_dist = (
                        result.get("distribution_mean_confidence") is not None
                        or (
                            result.get("distribution_alpha") is not None
                            and result.get("distribution_beta") is not None
                        )
                    )
                    if not has_dist:
                        mean, std = parse_mean_std(raw) if isinstance(raw, str) else (None, None)
                        alpha, beta_param = (
                            parse_alpha_beta(raw) if isinstance(raw, str) else (None, None)
                        )
                        mean_clamped = None if mean is None else max(0.0, min(1.0, mean))
                        std_clamped = None if std is None else max(0.0, std)
                        result["distribution_mean_confidence"] = mean_clamped
                        result["distribution_std"] = std_clamped
                        result["distribution_alpha"] = alpha
                        result["distribution_beta"] = beta_param
                        result["distribution_parse_failed"] = (
                            (mean is None or std is None)
                            and (alpha is None or beta_param is None)
                        )

                if needs_hedge_mapper:
                    has_mapper = (
                        result.get("hedge_mapper_mean_confidence") is not None
                        and result.get("hedge_mapper_alpha") is not None
                        and result.get("hedge_mapper_beta") is not None
                    )
                    if overwrite_hedge_mapper:
                        has_mapper = False
                    if not has_mapper:
                        if hedge_mapper is None:
                            hedge_mapper = _build_hedge_similarity_mapper(
                                verbose=False,
                                log_topk_matches=False,
                            )
                        confidence_text = _extract_hedge_text_for_mapper(result)
                        if confidence_text and hedge_mapper is not None:
                            try:
                                dist = hedge_mapper.predict_distribution(confidence_text)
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


def _evaluate_payload(
    inference_payload,
    n_bins,
    hedge_mapper_override=None,
    overwrite_hedge_mapper=False,
):
    raw_by_method = inference_payload.get("raw_by_method", {})
    config = dict(inference_payload.get("config", {}))

    method_channels = config.get("method_evaluation_channels") or _default_method_channels()
    config["method_evaluation_channels"] = method_channels
    _enrich_non_logit_confidence(
        raw_by_method,
        method_channels,
        hedge_mapper_override=hedge_mapper_override,
        overwrite_hedge_mapper=overwrite_hedge_mapper,
    )

    metrics = {}
    for method_name, by_lang in raw_by_method.items():
        channels = method_channels.get(method_name)
        if not channels:
            channels = _default_method_channels().get(method_name, ["abcd_logits"])
        metrics[method_name] = _compute_method_metrics(
            method_name=method_name,
            channels=channels,
            results_by_lang=by_lang,
            n_bins=n_bins,
        )

    metrics_by_correctness = _compute_metrics_by_correctness_variants(
        raw_by_method=raw_by_method,
        method_channels=method_channels,
        n_bins=n_bins,
    )

    return {
        "config": config,
        "metrics": metrics,
        "metrics_by_correctness": metrics_by_correctness,
        "raw_by_method": raw_by_method,
    }


def _to_float01(x):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(max(0.0, min(1.0, x)))
    return None


def _target_from_result(result, mode: str):
    exact = bool(result.get("correct", False))
    if mode == "exact":
        return exact
    if mode == "f1_05":
        f1 = _to_float01(result.get("f1"))
        if f1 is None:
            return exact
        return bool(f1 >= 0.5)
    if mode == "soft_f1":
        f1 = _to_float01(result.get("f1"))
        if f1 is None:
            return float(exact)
        return float(f1)
    raise ValueError(f"Unsupported target mode: {mode}")


def _is_binary_targets(values):
    seen = set()
    for v in values:
        if isinstance(v, bool):
            seen.add(int(v))
        elif isinstance(v, (int, float)):
            if abs(float(v) - 0.0) < 1e-12:
                seen.add(0)
            elif abs(float(v) - 1.0) < 1e-12:
                seen.add(1)
            else:
                return False
        else:
            return False
    return seen.issubset({0, 1})


def _compute_channel_metrics_with_target_mode(
    channel_name,
    results_by_lang,
    n_bins,
    target_mode: str,
):
    standard_ece_per_lang = {}
    distributional_ece_per_lang = {}
    auroc_per_lang = {}
    brier_per_lang = {}
    counts_per_lang = {}

    all_conf = []
    all_target = []
    all_beta_params = []
    all_beta_target = []

    for lang, lang_results in results_by_lang.items():
        lang_conf = []
        lang_target = []
        lang_beta_params = []
        lang_beta_target = []

        for r in lang_results:
            obs = _extract_channel_observation(channel_name, r)
            target = _target_from_result(r, target_mode)

            conf = obs.get("confidence")
            if isinstance(conf, (int, float)) and 0.0 <= float(conf) <= 1.0:
                lang_conf.append(float(conf))
                lang_target.append(float(target))
                all_conf.append(float(conf))
                all_target.append(float(target))

            beta_params = obs.get("beta_params")
            if beta_params is not None:
                lang_beta_params.append(beta_params)
                lang_beta_target.append(float(target))
                all_beta_params.append(beta_params)
                all_beta_target.append(float(target))

        standard_ece_per_lang[lang] = (
            compute_ece(lang_conf, lang_target, n_bins=n_bins)[0] if lang_conf else None
        )
        distributional_ece_per_lang[lang] = (
            compute_distributional_ece(lang_beta_params, lang_beta_target, n_bins=n_bins)
            if lang_beta_params
            else None
        )
        auroc_per_lang[lang] = (
            compute_auroc(lang_conf, lang_target)
            if lang_conf and _is_binary_targets(lang_target)
            else None
        )
        brier_per_lang[lang] = compute_brier_score(lang_conf, lang_target) if lang_conf else None
        counts_per_lang[lang] = {
            "n_total": len(lang_results),
            "n_with_confidence": len(lang_conf),
            "n_with_distribution_params": len(lang_beta_params),
        }

    valid_standard_ece = [v for v in standard_ece_per_lang.values() if v is not None]
    valid_distributional_ece = [v for v in distributional_ece_per_lang.values() if v is not None]
    valid_auroc = [v for v in auroc_per_lang.values() if v is not None]
    valid_brier = [v for v in brier_per_lang.values() if v is not None]

    macro_standard_ece = (
        float(sum(valid_standard_ece) / len(valid_standard_ece)) if valid_standard_ece else None
    )
    macro_distributional_ece = (
        float(sum(valid_distributional_ece) / len(valid_distributional_ece))
        if valid_distributional_ece
        else None
    )
    macro_auroc = float(sum(valid_auroc) / len(valid_auroc)) if valid_auroc else None
    macro_brier = float(sum(valid_brier) / len(valid_brier)) if valid_brier else None

    global_standard_ece = compute_ece(all_conf, all_target, n_bins=n_bins)[0] if all_conf else None
    global_distributional_ece = (
        compute_distributional_ece(all_beta_params, all_beta_target, n_bins=n_bins)
        if all_beta_params
        else None
    )
    global_auroc = (
        compute_auroc(all_conf, all_target) if all_conf and _is_binary_targets(all_target) else None
    )
    global_brier = compute_brier_score(all_conf, all_target) if all_conf else None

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


def _compute_method_metrics_with_target_mode(method_name, channels, results_by_lang, n_bins, target_mode):
    return {
        "method": method_name,
        "evaluation_channels": channels,
        "channels": {
            channel: _compute_channel_metrics_with_target_mode(
                channel_name=channel,
                results_by_lang=results_by_lang,
                n_bins=n_bins,
                target_mode=target_mode,
            )
            for channel in channels
        },
    }


def _compute_metrics_by_correctness_variants(raw_by_method, method_channels, n_bins):
    variants = {
        "exact": {},
        "f1_05": {},
        "soft_f1": {},
    }
    for variant_name in variants.keys():
        for method_name, by_lang in raw_by_method.items():
            channels = method_channels.get(method_name)
            if not channels:
                channels = _default_method_channels().get(method_name, ["abcd_logits"])
            if variant_name == "exact":
                variants[variant_name][method_name] = _compute_method_metrics(
                    method_name=method_name,
                    channels=channels,
                    results_by_lang=by_lang,
                    n_bins=n_bins,
                )
            else:
                variants[variant_name][method_name] = _compute_method_metrics_with_target_mode(
                    method_name=method_name,
                    channels=channels,
                    results_by_lang=by_lang,
                    n_bins=n_bins,
                    target_mode=variant_name,
                )
    return variants


def _save_evaluation_outputs(eval_payload, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    metrics_path = os.path.join(out_dir, "metrics_summary.json")
    overall_metrics_long_json = os.path.join(out_dir, "overall_metrics_long.json")
    overall_metrics_long_csv = os.path.join(out_dir, "overall_metrics_long.csv")
    per_datapoint_long_jsonl = os.path.join(out_dir, "per_datapoint_long.jsonl")
    per_datapoint_long_csv = os.path.join(out_dir, "per_datapoint_long.csv")

    overall_rows = _build_overall_metrics_long(eval_payload)
    per_datapoint_rows = _build_per_datapoint_long(eval_payload)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": eval_payload["config"],
                "metrics": eval_payload["metrics"],
                "metrics_by_correctness": eval_payload.get("metrics_by_correctness", {}),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(overall_metrics_long_json, "w", encoding="utf-8") as f:
        json.dump(overall_rows, f, indent=2, ensure_ascii=False)

    _write_csv(overall_metrics_long_csv, overall_rows)

    with open(per_datapoint_long_jsonl, "w", encoding="utf-8") as f:
        for row in per_datapoint_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_csv(per_datapoint_long_csv, per_datapoint_rows)

    variant_metrics_path = os.path.join(out_dir, "metrics_summary_correctness_variants.json")
    with open(variant_metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": eval_payload["config"],
                "metrics_by_correctness": eval_payload.get("metrics_by_correctness", {}),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    variant_rows = []
    for variant_name, metrics in (eval_payload.get("metrics_by_correctness") or {}).items():
        payload_variant = {
            "config": eval_payload["config"],
            "metrics": metrics,
            "raw_by_method": eval_payload.get("raw_by_method", {}),
        }
        rows = _build_overall_metrics_long(payload_variant)
        for row in rows:
            r = dict(row)
            r["correctness_variant"] = variant_name
            variant_rows.append(r)

    variant_overall_json = os.path.join(out_dir, "overall_metrics_long_correctness_variants.json")
    variant_overall_csv = os.path.join(out_dir, "overall_metrics_long_correctness_variants.csv")
    with open(variant_overall_json, "w", encoding="utf-8") as f:
        json.dump(variant_rows, f, indent=2, ensure_ascii=False)
    _write_csv(variant_overall_csv, variant_rows)

    return {
        "metrics_summary": metrics_path,
        "overall_metrics_long_json": overall_metrics_long_json,
        "overall_metrics_long_csv": overall_metrics_long_csv,
        "per_datapoint_long_jsonl": per_datapoint_long_jsonl,
        "per_datapoint_long_csv": per_datapoint_long_csv,
        "metrics_summary_correctness_variants": variant_metrics_path,
        "overall_metrics_long_correctness_variants_json": variant_overall_json,
        "overall_metrics_long_correctness_variants_csv": variant_overall_csv,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inference_path",
        required=True,
        help="Path to inference payload JSON (e.g., raw_outputs_with_logits.json).",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Directory to write evaluation outputs (default: same dir as inference file).",
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=ECE_N_BINS,
        help="Number of bins for ECE/Dist-ECE calculations.",
    )
    parser.add_argument(
        "--hedge_similarity_tuning_summary",
        default=None,
        help=(
            "Optional tuning summary JSON path. If provided, load the best "
            "similarity trial config from this file and use it for hedge mapping."
        ),
    )
    parser.add_argument(
        "--hedge_similarity_scope_name",
        default=None,
        help=(
            "Optional scope name for scope-based tuning summaries "
            "(e.g. combined_en_fr_hi_it)."
        ),
    )
    parser.add_argument(
        "--hedge_similarity_config_json",
        default=None,
        help=(
            "Optional JSON file containing a SimilarityMapperConfig-compatible "
            "object. If set, takes precedence over --hedge_similarity_tuning_summary."
        ),
    )
    parser.add_argument(
        "--overwrite_hedge_mapper",
        action="store_true",
        help=(
            "Force recomputation of hedge mapper fields even when they are already "
            "present in the inference payload."
        ),
    )
    args = parser.parse_args()

    inference_path = Path(args.inference_path).resolve()
    payload = _load_payload(str(inference_path))

    hedge_mapper_override = None
    if args.hedge_similarity_config_json:
        with open(args.hedge_similarity_config_json, "r", encoding="utf-8") as f:
            trial_config = json.load(f)
        hedge_mapper_override = _build_similarity_mapper_from_trial_config(
            trial_config,
            csv_path=None,
        )
    elif args.hedge_similarity_tuning_summary:
        selection = _extract_best_similarity_trial_config(
            args.hedge_similarity_tuning_summary,
            scope_name=args.hedge_similarity_scope_name,
        )
        trial_config = selection["trial_config"]
        csv_path = selection["csv_path"]
        hedge_mapper_override = _build_similarity_mapper_from_trial_config(
            trial_config,
            csv_path=csv_path,
        )

    eval_payload = _evaluate_payload(
        payload,
        n_bins=args.n_bins,
        hedge_mapper_override=hedge_mapper_override,
        overwrite_hedge_mapper=args.overwrite_hedge_mapper,
    )

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = str(inference_path.parent)

    saved_paths = _save_evaluation_outputs(eval_payload, out_dir)

    print("\nSaved evaluation outputs:")
    for _, p in saved_paths.items():
        print(f"  - {p}")


if __name__ == "__main__":
    main()
