"""
experiments/experiments_inference.py

Inference-only runner for the experiments setup.

This script runs model inference for all experiments methods and writes
rich prediction artifacts. It does not write evaluation metrics files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ECE_N_BINS, RESULTS_DIR
from experiments.run_main_experiment import (
    METHOD_CONFIGS,
    _slugify_for_path,
    run,
)


def _build_prediction_rows(payload):
    rows = []
    config = payload.get("config", {})
    for method_name, by_lang in (payload.get("raw_by_method") or {}).items():
        for lang, lang_results in by_lang.items():
            for idx, result in enumerate(lang_results):
                rows.append(
                    {
                        "model_spec": config.get("model_spec"),
                        "model_variant": config.get("model_variant"),
                        "model_name": config.get("model_name"),
                        "method": method_name,
                        "language": lang,
                        "row_in_method_lang": idx,
                        "sample_id": result.get("sample_id", ""),
                        "subject": result.get("subject", ""),
                        "question": result.get("question", ""),
                        "gold_answer": result.get("gold_answer"),
                        "predicted_letter": result.get("predicted_letter"),
                        "correct": bool(result.get("correct", False)),
                        "confidence": result.get("confidence"),
                        "prompt_style": result.get("prompt_style"),
                        "runner_type": result.get("runner_type"),
                        "icl_used": bool(result.get("icl_used", False)),
                        "icl_n_shots": result.get("icl_n_shots"),
                        "prediction": result,
                    }
                )
    return rows


def _build_prediction_rows_csv(payload):
    rows = []
    config = payload.get("config", {})
    for method_name, by_lang in (payload.get("raw_by_method") or {}).items():
        for lang, lang_results in by_lang.items():
            for idx, result in enumerate(lang_results):
                rows.append(
                    {
                        "model_spec": config.get("model_spec"),
                        "model_name": config.get("model_name"),
                        "method": method_name,
                        "language": lang,
                        "row_in_method_lang": idx,
                        "sample_id": result.get("sample_id", ""),
                        "subject": result.get("subject", ""),
                        "gold_answer": result.get("gold_answer"),
                        "predicted_letter": result.get("predicted_letter"),
                        "correct": bool(result.get("correct", False)),
                        "confidence": result.get("confidence"),
                        "verbalized_percentage_confidence": result.get("verbalized_percentage_confidence"),
                        "distribution_mean_confidence": result.get("distribution_mean_confidence"),
                        "distribution_std": result.get("distribution_std"),
                        "distribution_alpha": result.get("distribution_alpha"),
                        "distribution_beta": result.get("distribution_beta"),
                        "hedge_mapper_mean_confidence": result.get("hedge_mapper_mean_confidence"),
                        "hedge_mapper_std": result.get("hedge_mapper_std"),
                        "hedge_mapper_alpha": result.get("hedge_mapper_alpha"),
                        "hedge_mapper_beta": result.get("hedge_mapper_beta"),
                        "answer_field_letter": result.get("answer_field_letter"),
                        "answer_field_confidence": result.get("answer_field_confidence"),
                        "confidence_field_letter": result.get("confidence_field_letter"),
                        "confidence_field_confidence": result.get("confidence_field_confidence"),
                        "n_samples": result.get("n_samples"),
                        "n_parsed": result.get("n_parsed"),
                        "answer_counts": json.dumps(result.get("answer_counts", {}), ensure_ascii=False),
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


def _save_inference_outputs(payload, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    raw_path = os.path.join(out_dir, "raw_outputs_with_logits.json")
    inference_config_path = os.path.join(out_dir, "inference_config.json")
    predictions_detailed_jsonl = os.path.join(out_dir, "predictions_detailed.jsonl")
    predictions_detailed_csv = os.path.join(out_dir, "predictions_detailed.csv")

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(inference_config_path, "w", encoding="utf-8") as f:
        json.dump(payload.get("config", {}), f, indent=2, ensure_ascii=False)

    detailed_rows = _build_prediction_rows(payload)
    with open(predictions_detailed_jsonl, "w", encoding="utf-8") as f:
        for row in detailed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_csv(predictions_detailed_csv, _build_prediction_rows_csv(payload))

    return {
        "raw_outputs": raw_path,
        "inference_config": inference_config_path,
        "predictions_detailed_jsonl": predictions_detailed_jsonl,
        "predictions_detailed_csv": predictions_detailed_csv,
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
    parser.add_argument("--languages", nargs="+", default=["en", "fr", "de", "zh", "hi", "it", "ja"])
    parser.add_argument("--n_eval_per_lang", type=int, default=100)
    parser.add_argument("--n_icl_shots", type=int, default=5)
    parser.add_argument("--n_bins", type=int, default=ECE_N_BINS)
    parser.add_argument("--max_load_per_lang", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--generation_batch_size",
        type=int,
        default=None,
        help="Optional generation micro-batch size for batched prompt methods.",
    )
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
        out_root = os.path.join(RESULTS_DIR, f"inference_{stamp}")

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
            compute_metrics=False,
            compute_non_logit_confidence=False,
        )

        saved_paths = _save_inference_outputs(payload, out_dir)
        print(f"\nSaved inference outputs for model '{model_spec}':")
        for _, p in saved_paths.items():
            print(f"  - {p}")
        print(f"  - {incremental_predictions_path}")

        if args.save_examples:
            examples_path = args.examples_path
            if not examples_path:
                examples_path = os.path.join(out_dir, "prompt_output_examples.json")
            with open(examples_path, "w", encoding="utf-8") as f:
                json.dump(payload.get("examples", []), f, indent=2, ensure_ascii=False)
            print(f"  - {examples_path}")

        if args.print_examples:
            examples = payload.get("examples", [])
            if not examples:
                print("\nNo prompt/output examples were collected.")
            else:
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

        multi_run_summary.append(
            {
                "model_spec": model_spec,
                "model_name": payload.get("config", {}).get("model_name"),
                "out_dir": out_dir,
                "raw_outputs": saved_paths.get("raw_outputs"),
                "inference_config": saved_paths.get("inference_config"),
                "predictions_detailed_jsonl": saved_paths.get("predictions_detailed_jsonl"),
                "predictions_detailed_csv": saved_paths.get("predictions_detailed_csv"),
                "incremental_predictions": incremental_predictions_path,
            }
        )

    if len(model_specs) > 1:
        summary_path = os.path.join(out_root, "multi_model_inference_summary.json")
        Path(out_root).mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(multi_run_summary, f, indent=2, ensure_ascii=False)
        print(f"\nSaved multi-model inference summary:\n  - {summary_path}")


if __name__ == "__main__":
    main()
