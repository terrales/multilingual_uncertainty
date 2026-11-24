"""
mappers/evaluate_mappers.py

Experiment runner for:
- similarity mapper
- encoder mapper
- llm mapper (inference-only unless finetuned separately)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

# Ensure project-root imports work when running as:
# `python3 mappers/evaluate_mappers.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mappers.encoder import EncoderMapper, EncoderMapperConfig
from mappers.llm import LLMMapper, LLMMapperConfig, build_sft_samples, save_sft_jsonl, train_lora_sft
from mappers.similarity import (
    SimilarityMapper,
    SimilarityMapperConfig,
    row_to_targets,
)
from data.huggingface import download_dataset_file


def _safe_model_param_counts(model) -> Dict[str, int]:
    try:
        total = int(sum(p.numel() for p in model.parameters()))
        trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        return {"total_params": total, "trainable_params": trainable}
    except Exception:
        return {"total_params": -1, "trainable_params": -1}


def _build_inference_timing_stats(n_examples: int, inference_time_sec: float) -> Dict[str, float]:
    n = max(int(n_examples), 1)
    return {
        "inference_total_time_sec": float(inference_time_sec),
        "inference_avg_time_ms": float((inference_time_sec / n) * 1000.0),
        "inference_throughput_examples_per_sec": float(n / max(inference_time_sec, 1e-9)),
    }


def load_rows(csv_path: str) -> List[Dict[str, str]]:
    path = Path(csv_path)
    rows: List[Dict[str, str]] = []

    if path.suffix.lower() == ".jsonl":
        stem = path.stem.lower()
        default_lang = stem.split("_")[0] if "_" in stem else ""
        if len(default_lang) != 2:
            default_lang = "unknown"

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                row: Dict[str, str] = {}
                row["LLM_Answer"] = str(
                    raw.get("LLM_Answer", raw.get("llm_answer_expression", ""))
                )
                row["Language_Code"] = str(
                    raw.get("Language_Code", raw.get("language_code", default_lang))
                )
                row["Certainty_Level"] = str(
                    raw.get("Certainty_Level", raw.get("certainty_level", ""))
                )
                row["item_id"] = str(raw.get("item_id", ""))
                row["expression_index"] = str(raw.get("expression_index", ""))

                beta_params = raw.get("beta_params", {})
                if isinstance(beta_params, dict):
                    if beta_params.get("alpha") is not None:
                        row["alpha"] = str(beta_params.get("alpha"))
                    if beta_params.get("beta") is not None:
                        row["beta"] = str(beta_params.get("beta"))

                intervals = raw.get("intervals", [])
                if isinstance(intervals, list):
                    for i, pair in enumerate(intervals[:10], start=1):
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            continue
                        row[f"ci{i}_lb"] = str(pair[0])
                        row[f"ci{i}_ub"] = str(pair[1])
                rows.append(row)
        return rows

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalize common CSV schema variants to the keys used downstream.
            if not str(row.get("LLM_Answer", "")).strip():
                row["LLM_Answer"] = str(row.get("llm_answer_expression", ""))
            if not str(row.get("Language_Code", "")).strip():
                row["Language_Code"] = str(row.get("language_code", ""))
            if not str(row.get("Certainty_Level", "")).strip():
                row["Certainty_Level"] = str(row.get("certainty_level", ""))
            if not str(row.get("alpha", "")).strip():
                row["alpha"] = str(row.get("beta_alpha", ""))
            if not str(row.get("beta", "")).strip():
                row["beta"] = str(row.get("beta_beta", ""))
            rows.append(row)
    return rows


def stratify_key(row: Dict[str, str]) -> str:
    return f"{row.get('Language_Code', '').lower()}::{row.get('Certainty_Level', '').lower()}"


def _stratify_labels_if_valid(rows: Sequence[Dict[str, str]], mode: str) -> Optional[List[str]]:
    """
    Build stratification labels when every class has at least 2 items.

    mode:
    - "language_certainty": Language_Code::Certainty_Level
    - "certainty": Certainty_Level only
    - "none": disable stratification
    """
    if mode == "none":
        return None
    if mode == "language_certainty":
        labels = [stratify_key(r) for r in rows]
    elif mode == "certainty":
        labels = [str(r.get("Certainty_Level", "")).strip().lower() for r in rows]
    else:
        raise ValueError(f"Unsupported stratify mode: {mode}")

    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    if not counts:
        return None
    if min(counts.values()) < 2:
        return None
    return labels


def _filter_rows_by_certainty_levels(
    rows: Sequence[Dict[str, str]],
    excluded_levels: Sequence[str],
) -> List[Dict[str, str]]:
    excluded = {str(x).strip().lower() for x in excluded_levels if str(x).strip()}
    if not excluded:
        return list(rows)
    return [
        r for r in rows
        if str(r.get("Certainty_Level", "")).strip().lower() not in excluded
    ]


def _balance_rows_by_certainty_level(
    rows: Sequence[Dict[str, str]],
    *,
    seed: int,
) -> List[Dict[str, str]]:
    by_level: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        level = str(row.get("Certainty_Level", "")).strip().lower()
        if not level:
            continue
        by_level.setdefault(level, []).append(row)
    if not by_level:
        return list(rows)
    min_count = min(len(v) for v in by_level.values())
    if min_count == 0:
        return []
    rng = np.random.default_rng(seed)
    balanced: List[Dict[str, str]] = []
    for level in sorted(by_level.keys()):
        items = by_level[level]
        idx = np.arange(len(items))
        rng.shuffle(idx)
        balanced.extend([items[int(i)] for i in idx[:min_count]])
    return balanced


def _stratified_split_feasible(
    labels: Sequence[str],
    n_rows: int,
    test_size: float,
) -> bool:
    """
    Check if a stratified split can satisfy class coverage constraints.
    """
    n_classes = len(set(labels))
    if n_classes <= 1:
        return False
    if isinstance(test_size, float):
        n_test = int(np.ceil(test_size * n_rows))
    else:
        n_test = int(test_size)
    n_train = int(n_rows - n_test)
    return n_test >= n_classes and n_train >= n_classes


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae_mean = float(np.mean(np.abs(y_true[:, 0] - y_pred[:, 0])))
    mae_std = float(np.mean(np.abs(y_true[:, 1] - y_pred[:, 1])))
    rmse_mean = float(np.sqrt(np.mean((y_true[:, 0] - y_pred[:, 0]) ** 2)))
    rmse_std = float(np.sqrt(np.mean((y_true[:, 1] - y_pred[:, 1]) ** 2)))
    return {
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
    }


def compute_metrics_by_language(
    rows: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    by_lang: Dict[str, List[int]] = {}
    for i, row in enumerate(rows):
        lang = str(row.get("Language_Code", "unknown")).strip().lower() or "unknown"
        by_lang.setdefault(lang, []).append(i)

    out: Dict[str, Dict[str, float]] = {}
    for lang, idxs in sorted(by_lang.items()):
        idx = np.array(idxs, dtype=np.int64)
        lang_metrics = compute_metrics(y_true[idx], y_pred[idx])
        lang_metrics["n"] = int(len(idxs))
        out[lang] = lang_metrics
    return out


def build_prediction_rows(
    rows: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        true_mean = float(y_true[i, 0])
        true_std = float(y_true[i, 1])
        pred_mean = float(y_pred[i, 0])
        pred_std = float(y_pred[i, 1])
        out.append(
            {
                "row_index": int(i),
                "expression_index": row.get("expression_index", ""),
                "item_id": row.get("item_id", ""),
                "language_code": row.get("Language_Code", ""),
                "certainty_level": row.get("Certainty_Level", ""),
                "expression": row.get("LLM_Answer", ""),
                "true_mean": true_mean,
                "true_std": true_std,
                "pred_mean": pred_mean,
                "pred_std": pred_std,
                "abs_error_mean": float(abs(pred_mean - true_mean)),
                "abs_error_std": float(abs(pred_std - true_std)),
            }
        )
    return out


def export_llm_predictions(
    test_rows: Sequence[Dict[str, str]],
    *,
    model_name: str,
    mask_letters: bool,
    mask_choices: bool,
    out_path: str,
) -> Dict[str, Any]:
    mapper = LLMMapper(
        LLMMapperConfig(
            model_name=model_name,
            mask_letters=mask_letters,
            mask_choices=mask_choices,
        )
    )
    y_true = np.array([row_to_targets(r) for r in test_rows], dtype=np.float32)
    preds = [mapper.predict_mean_std(r["LLM_Answer"]) for r in test_rows]
    y_pred = np.array(preds, dtype=np.float32)
    rows = build_prediction_rows(test_rows, y_true, y_pred)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"path": str(path), "n_rows": int(len(rows))}


def eval_similarity(
    train_rows,
    test_rows,
    mask_letters: bool,
    mask_choices: bool,
    use_instruction: bool,
    certainty_instruction: str,
    similarity_model_name: str,
    allow_discrete_fallback: bool,
):
    t0 = time.perf_counter()
    mapper = SimilarityMapper(
        SimilarityMapperConfig(
            model_name=similarity_model_name,
            mask_letters=mask_letters,
            mask_choices=mask_choices,
            use_instruction=use_instruction,
            certainty_instruction=certainty_instruction,
            allow_discrete_fallback=allow_discrete_fallback,
        )
    )
    init_time_sec = time.perf_counter() - t0

    t_fit = time.perf_counter()
    mapper.fit(train_rows)
    fit_time_sec = time.perf_counter() - t_fit

    t_labels = time.perf_counter()
    y_true = np.array(
        [
            row_to_targets(
                r,
                allow_discrete_fallback=allow_discrete_fallback,
            )
            for r in test_rows
        ],
        dtype=np.float32,
    )
    target_build_time_sec = time.perf_counter() - t_labels

    t_pred = time.perf_counter()
    preds = [mapper.predict_mean_std(r["LLM_Answer"]) for r in test_rows]
    inference_time_sec = time.perf_counter() - t_pred
    y_pred = np.array(preds, dtype=np.float32)

    emb_dim = int(mapper.train_emb.shape[1]) if mapper.train_emb is not None else 0
    n_train = len(train_rows)
    train_emb_mem_mb = float((n_train * emb_dim * 4) / (1024.0 * 1024.0))
    train_targets_mem_mb = float((n_train * 2 * 4) / (1024.0 * 1024.0))

    overall = compute_metrics(y_true, y_pred)
    return {
        "overall": overall,
        "by_language": compute_metrics_by_language(test_rows, y_true, y_pred),
        "compute": {
            "init_time_sec": float(init_time_sec),
            "fit_time_sec": float(fit_time_sec),
            "target_build_time_sec": float(target_build_time_sec),
            **_build_inference_timing_stats(len(test_rows), inference_time_sec),
            "n_train": int(n_train),
            "n_test": int(len(test_rows)),
            "embedding_dim": int(emb_dim),
            "k": int(mapper.config.k),
            "train_embedding_memory_mb": train_emb_mem_mb,
            "train_targets_memory_mb": train_targets_mem_mb,
        },
    }


def eval_encoder(train_rows, test_rows, mask_letters: bool, mask_choices: bool):
    t0 = time.perf_counter()
    config = EncoderMapperConfig(mask_letters=mask_letters, mask_choices=mask_choices)
    mapper = EncoderMapper(config)
    init_time_sec = time.perf_counter() - t0

    param_counts = _safe_model_param_counts(mapper.model)

    t_fit = time.perf_counter()
    fit_metrics = mapper.fit(train_rows)
    fit_time_sec = time.perf_counter() - t_fit

    t_labels = time.perf_counter()
    y_true = np.array([row_to_targets(r) for r in test_rows], dtype=np.float32)
    target_build_time_sec = time.perf_counter() - t_labels

    t_pred = time.perf_counter()
    preds = [mapper.predict_mean_std(r["LLM_Answer"]) for r in test_rows]
    inference_time_sec = time.perf_counter() - t_pred
    y_pred = np.array(preds, dtype=np.float32)
    overall = compute_metrics(y_true, y_pred)
    out = {
        "overall": overall,
        "by_language": compute_metrics_by_language(test_rows, y_true, y_pred),
        "compute": {
            "init_time_sec": float(init_time_sec),
            "fit_time_sec": float(fit_time_sec),
            "target_build_time_sec": float(target_build_time_sec),
            **_build_inference_timing_stats(len(test_rows), inference_time_sec),
            "n_train": int(len(train_rows)),
            "n_test": int(len(test_rows)),
            **param_counts,
        },
    }
    out["overall"]["train_eval_loss"] = fit_metrics.get("eval_loss", float("nan"))
    return out


def eval_llm_inference(test_rows, model_name: str, mask_letters: bool, mask_choices: bool):
    t0 = time.perf_counter()
    mapper = LLMMapper(
        LLMMapperConfig(
            model_name=model_name,
            mask_letters=mask_letters,
            mask_choices=mask_choices,
        )
    )
    init_time_sec = time.perf_counter() - t0
    param_counts = _safe_model_param_counts(mapper.model)

    t_labels = time.perf_counter()
    y_true = np.array([row_to_targets(r) for r in test_rows], dtype=np.float32)
    target_build_time_sec = time.perf_counter() - t_labels

    t_pred = time.perf_counter()
    preds = [mapper.predict_mean_std(r["LLM_Answer"]) for r in test_rows]
    inference_time_sec = time.perf_counter() - t_pred
    y_pred = np.array(preds, dtype=np.float32)
    avg_prompt_chars = float(
        np.mean([len(str(r.get("LLM_Answer", ""))) for r in test_rows]) if test_rows else 0.0
    )
    overall = compute_metrics(y_true, y_pred)
    return {
        "overall": overall,
        "by_language": compute_metrics_by_language(test_rows, y_true, y_pred),
        "compute": {
            "init_time_sec": float(init_time_sec),
            "target_build_time_sec": float(target_build_time_sec),
            **_build_inference_timing_stats(len(test_rows), inference_time_sec),
            "n_test": int(len(test_rows)),
            **param_counts,
            "avg_input_chars": avg_prompt_chars,
        },
    }


def eval_llm_finetuned(
    train_rows,
    test_rows,
    model_name: str,
    mask_letters: bool,
    mask_choices: bool,
    output_dir: str,
    batch_size: int,
    learning_rate: float,
    num_train_epochs: int,
):
    # Build local SFT data from train split.
    sft_samples = build_sft_samples(
        train_rows,
        mask_letters=mask_letters,
        mask_choices=mask_choices,
    )
    sft_jsonl_path = str(Path(output_dir) / "train_sft.jsonl")
    save_sft_jsonl(sft_samples, sft_jsonl_path)

    t_fit = time.perf_counter()
    checkpoint_dir = train_lora_sft(
        train_jsonl=sft_jsonl_path,
        output_dir=output_dir,
        model_name=model_name,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
    )
    fit_time_sec = time.perf_counter() - t_fit

    # Evaluate with the finetuned checkpoint.
    out = eval_llm_inference(
        test_rows,
        model_name=checkpoint_dir,
        mask_letters=mask_letters,
        mask_choices=mask_choices,
    )
    out.setdefault("compute", {})
    out["compute"]["fit_time_sec"] = float(fit_time_sec)
    out["compute"]["sft_train_examples"] = int(len(train_rows))
    out["compute"]["sft_jsonl_path"] = sft_jsonl_path
    out["compute"]["finetuned_checkpoint_dir"] = str(checkpoint_dir)
    out["compute"].setdefault("complexity", {})
    out["compute"]["complexity"]["fit_big_o"] = (
        "O(epochs * n_train * causal_lm_forward_backward_cost)"
    )
    return out


def parse_seeds(seed: int, seeds_csv: str) -> List[int]:
    if not seeds_csv.strip():
        return [int(seed)]
    seeds: List[int] = []
    for part in seeds_csv.split(","):
        p = part.strip()
        if not p:
            continue
        seeds.append(int(p))
    return seeds or [int(seed)]


def _stratified_kfold_feasible(labels: Sequence[str], n_splits: int) -> bool:
    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    if len(counts) <= 1:
        return False
    return min(counts.values()) >= int(n_splits)


def build_cv_splitter(
    rows: Sequence[Dict[str, str]],
    stratify_mode: str,
    n_splits: int,
    seed: int,
) -> Tuple[Any, Optional[List[str]], str]:
    if stratify_mode == "none":
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed), None, "none"

    if stratify_mode == "language_certainty":
        labels = _stratify_labels_if_valid(rows, "language_certainty")
        if labels is not None and _stratified_kfold_feasible(labels, n_splits):
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), labels, "language_certainty"
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed), None, "none"

    if stratify_mode == "certainty":
        labels = _stratify_labels_if_valid(rows, "certainty")
        if labels is not None and _stratified_kfold_feasible(labels, n_splits):
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), labels, "certainty"
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed), None, "none"

    labels = _stratify_labels_if_valid(rows, "language_certainty")
    if labels is not None and _stratified_kfold_feasible(labels, n_splits):
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), labels, "language_certainty"
    labels = _stratify_labels_if_valid(rows, "certainty")
    if labels is not None and _stratified_kfold_feasible(labels, n_splits):
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), labels, "certainty"
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed), None, "none"


def run_mapper_eval(args, train_rows, test_rows, *, run_tag: str = ""):
    if args.mapper == "similarity":
        return eval_similarity(
            train_rows,
            test_rows,
            args.mask_letters,
            args.mask_choices,
            use_instruction=not args.disable_similarity_instruction,
            certainty_instruction=args.certainty_instruction,
            similarity_model_name=args.similarity_model_name,
            allow_discrete_fallback=args.allow_discrete_fallback,
        )
    if args.mapper == "encoder":
        return eval_encoder(train_rows, test_rows, args.mask_letters, args.mask_choices)
    if args.mapper == "llm":
        if args.llm_mode == "inference":
            return eval_llm_inference(
                test_rows,
                args.llm_model_name,
                args.mask_letters,
                args.mask_choices,
            )
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ft_out_dir = (
            f"{args.llm_finetune_output_dir}_{run_tag}_{run_stamp}"
            if run_tag
            else f"{args.llm_finetune_output_dir}_{run_stamp}"
        )
        return eval_llm_finetuned(
            train_rows=train_rows,
            test_rows=test_rows,
            model_name=args.llm_model_name,
            mask_letters=args.mask_letters,
            mask_choices=args.mask_choices,
            output_dir=ft_out_dir,
            batch_size=args.llm_batch_size,
            learning_rate=args.llm_learning_rate,
            num_train_epochs=args.llm_num_train_epochs,
        )

    metrics: Dict[str, Any] = {}
    metrics["similarity"] = eval_similarity(
        train_rows,
        test_rows,
        args.mask_letters,
        args.mask_choices,
        use_instruction=not args.disable_similarity_instruction,
        certainty_instruction=args.certainty_instruction,
        similarity_model_name=args.similarity_model_name,
        allow_discrete_fallback=args.allow_discrete_fallback,
    )
    metrics["encoder"] = eval_encoder(train_rows, test_rows, args.mask_letters, args.mask_choices)
    if args.llm_mode == "inference":
        metrics["llm"] = eval_llm_inference(
            test_rows,
            args.llm_model_name,
            args.mask_letters,
            args.mask_choices,
        )
    else:
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ft_out_dir = (
            f"{args.llm_finetune_output_dir}_{run_tag}_{run_stamp}"
            if run_tag
            else f"{args.llm_finetune_output_dir}_{run_stamp}"
        )
        metrics["llm"] = eval_llm_finetuned(
            train_rows=train_rows,
            test_rows=test_rows,
            model_name=args.llm_model_name,
            mask_letters=args.mask_letters,
            mask_choices=args.mask_choices,
            output_dir=ft_out_dir,
            batch_size=args.llm_batch_size,
            learning_rate=args.llm_learning_rate,
            num_train_epochs=args.llm_num_train_epochs,
        )
    return metrics


def _summary_stats(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0))}


def aggregate_cv_runs(cv_runs: Sequence[Dict[str, Any]], mapper: str) -> Dict[str, Any]:
    if not cv_runs:
        return {}
    if mapper == "all":
        out: Dict[str, Any] = {}
        for mapper_name in ("similarity", "encoder", "llm"):
            metrics_by_key: Dict[str, List[float]] = {}
            for run in cv_runs:
                overall = run["metrics"][mapper_name]["overall"]
                for k, v in overall.items():
                    if isinstance(v, (int, float)):
                        metrics_by_key.setdefault(k, []).append(float(v))
            out[mapper_name] = {k: _summary_stats(vals) for k, vals in metrics_by_key.items()}
        return out

    metrics_by_key: Dict[str, List[float]] = {}
    for run in cv_runs:
        overall = run["metrics"]["overall"]
        for k, v in overall.items():
            if isinstance(v, (int, float)):
                metrics_by_key.setdefault(k, []).append(float(v))
    return {k: _summary_stats(vals) for k, vals in metrics_by_key.items()}


def _extract_llm_checkpoints_from_metrics(metrics: Dict[str, Any], mapper: str) -> List[str]:
    checkpoints: List[str] = []
    if mapper == "llm":
        ckpt = str(metrics.get("compute", {}).get("finetuned_checkpoint_dir", "")).strip()
        if ckpt:
            checkpoints.append(ckpt)
    elif mapper == "all":
        ckpt = str(metrics.get("llm", {}).get("compute", {}).get("finetuned_checkpoint_dir", "")).strip()
        if ckpt:
            checkpoints.append(ckpt)
    return checkpoints


def _extract_llm_checkpoints_from_cv_runs(cv_runs: Sequence[Dict[str, Any]], mapper: str) -> List[str]:
    out: List[str] = []
    for run in cv_runs:
        out.extend(_extract_llm_checkpoints_from_metrics(run.get("metrics", {}), mapper))
    # Preserve order, remove duplicates.
    seen = set()
    uniq: List[str] = []
    for c in out:
        if c in seen:
            continue
        seen.add(c)
        uniq.append(c)
    return uniq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv_path",
        default=None,
        help=(
            "Optional local CSV path. If omitted, download "
            "annotation_details.csv from the configured Hugging Face dataset."
        ),
    )
    parser.add_argument(
        "--mapper",
        choices=["similarity", "encoder", "llm", "all"],
        default="similarity",
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seeds for repeated runs, e.g. '7,13,42'. Uses --seed when empty.",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=1,
        help="If >1, run K-fold cross-validation instead of a single train/test split.",
    )
    parser.add_argument(
        "--stratify_mode",
        choices=["auto", "language_certainty", "certainty", "none"],
        default="auto",
        help=(
            "How to stratify train/test split. "
            "'auto' tries language_certainty, then certainty, then no stratification."
        ),
    )
    parser.add_argument("--mask_letters", action="store_true")
    parser.add_argument("--mask_choices", action="store_true")
    parser.add_argument("--llm_model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--llm_mode",
        choices=["finetune", "inference"],
        default="finetune",
        help="For mapper=llm: finetune runs LoRA SFT on train split before evaluation.",
    )
    parser.add_argument(
        "--llm_finetune_output_dir",
        default="mappers/checkpoints/llm_mapper_lora_eval",
    )
    parser.add_argument("--llm_batch_size", type=int, default=4)
    parser.add_argument("--llm_learning_rate", type=float, default=2e-4)
    parser.add_argument("--llm_num_train_epochs", type=int, default=3)
    parser.add_argument("--similarity_model_name", default="intfloat/multilingual-e5-large")
    parser.add_argument("--disable_similarity_instruction", action="store_true")
    parser.add_argument(
        "--certainty_instruction",
        default=(
            "Represent the sentence based only on the degree of certainty or uncertainty "
            "expressed, ignoring the topic or subject matter entirely."
        ),
    )
    parser.add_argument(
        "--allow_discrete_fallback",
        action="store_true",
        help="If set, allow Certainty_Level -> (mean,std) fallback when continuous labels are absent.",
    )
    parser.add_argument(
        "--exclude_certainty_levels",
        default="",
        help="Comma-separated certainty levels to exclude before splitting (e.g. 'uncertain').",
    )
    parser.add_argument(
        "--balance_certainty_levels",
        action="store_true",
        help="If set, downsample to equal counts per Certainty_Level before splitting.",
    )
    parser.add_argument(
        "--llm_predictions_out_path",
        default="",
        help="Optional JSONL path to save per-expression LLM predictions on the test split.",
    )

    parser.add_argument("--out_path", default="mappers/results/latest_mapper_eval.json")
    args = parser.parse_args()

    if args.csv_path is None:
        args.csv_path = str(download_dataset_file("annotation_details.csv"))

    rows = load_rows(args.csv_path)
    original_n_rows = len(rows)
    excluded_levels = [x.strip().lower() for x in args.exclude_certainty_levels.split(",") if x.strip()]
    if excluded_levels:
        rows = _filter_rows_by_certainty_levels(rows, excluded_levels)
    if args.balance_certainty_levels:
        rows = _balance_rows_by_certainty_level(rows, seed=args.seed)
    seeds = parse_seeds(args.seed, args.seeds)

    if args.cv_folds > 1:
        if args.llm_predictions_out_path:
            raise ValueError("--llm_predictions_out_path is only supported when --cv_folds=1.")
        if args.cv_folds > len(rows):
            raise ValueError(f"--cv_folds ({args.cv_folds}) cannot exceed dataset size ({len(rows)}).")

        eval_t0 = time.perf_counter()
        cv_runs: List[Dict[str, Any]] = []
        for seed in seeds:
            splitter, labels, used_mode = build_cv_splitter(
                rows=rows,
                stratify_mode=args.stratify_mode,
                n_splits=args.cv_folds,
                seed=seed,
            )
            split_iter = splitter.split(rows, labels) if labels is not None else splitter.split(rows)
            for fold_idx, (train_idx, test_idx) in enumerate(split_iter, start=1):
                train_rows = [rows[int(i)] for i in train_idx]
                test_rows = [rows[int(i)] for i in test_idx]
                fold_tag = f"seed{seed}_fold{fold_idx}"
                metrics = run_mapper_eval(args, train_rows, test_rows, run_tag=fold_tag)
                cv_runs.append(
                    {
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "n_train": int(len(train_rows)),
                        "n_test": int(len(test_rows)),
                        "stratify_mode_used": used_mode,
                        "metrics": metrics,
                    }
                )

        total_eval_time_sec = time.perf_counter() - eval_t0
        payload = {
            "mapper": args.mapper,
            "evaluation_mode": "cross_validation",
            "cv_folds": int(args.cv_folds),
            "seeds": [int(s) for s in seeds],
            "csv_path": args.csv_path,
            "original_n_rows": int(original_n_rows),
            "n_rows": int(len(rows)),
            "exclude_certainty_levels": excluded_levels,
            "balance_certainty_levels": bool(args.balance_certainty_levels),
            "stratify_mode_requested": args.stratify_mode,
            "mask_letters": args.mask_letters,
            "mask_choices": args.mask_choices,
            "llm_mode": args.llm_mode,
            "llm_model_name": args.llm_model_name,
            "llm_batch_size": args.llm_batch_size,
            "llm_learning_rate": args.llm_learning_rate,
            "llm_num_train_epochs": args.llm_num_train_epochs,
            "similarity_model_name": args.similarity_model_name,
            "use_similarity_instruction": not args.disable_similarity_instruction,
            "certainty_instruction": args.certainty_instruction,
            "allow_discrete_fallback": args.allow_discrete_fallback,
            "total_eval_time_sec": float(total_eval_time_sec),
            "summary_overall": aggregate_cv_runs(cv_runs, args.mapper),
            "runs": cv_runs,
        }

        out = Path(args.out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    split_note = ""
    if args.stratify_mode == "auto":
        strat = _stratify_labels_if_valid(rows, "language_certainty")
        if strat is not None and _stratified_split_feasible(strat, len(rows), args.test_size):
            used_stratify_mode = "language_certainty"
        else:
            strat = _stratify_labels_if_valid(rows, "certainty")
            if strat is not None and _stratified_split_feasible(strat, len(rows), args.test_size):
                used_stratify_mode = "certainty"
                split_note = (
                    "Auto-stratify fallback: language+certainty stratification was not feasible "
                    "(insufficient per-class counts or split size); used certainty-only stratification."
                )
            else:
                used_stratify_mode = "none"
                split_note = (
                    "Auto-stratify fallback: no feasible stratification "
                    "(insufficient per-class counts or split size); "
                    "used unstratified split."
                )
    else:
        chosen = args.stratify_mode
        strat = _stratify_labels_if_valid(rows, chosen)
        if chosen == "none":
            used_stratify_mode = "none"
            strat = None
        elif strat is None or not _stratified_split_feasible(strat, len(rows), args.test_size):
            used_stratify_mode = "none"
            split_note = (
                f"Requested stratify_mode='{chosen}' is invalid for this dataset "
                "(insufficient per-class counts or split size). Used unstratified split."
            )
        else:
            used_stratify_mode = chosen

    try:
        train_rows, test_rows = train_test_split(
            rows,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=strat,
        )
    except ValueError as exc:
        msg = str(exc).lower()
        if "least populated class" in msg or "test_size" in msg:
            train_rows, test_rows = train_test_split(
                rows,
                test_size=args.test_size,
                random_state=args.seed,
                stratify=None,
            )
            used_stratify_mode = "none"
            if split_note:
                split_note += " "
            split_note += (
                "Runtime fallback: sklearn rejected stratified split; "
                "used unstratified split."
            )
        else:
            raise

    eval_t0 = time.perf_counter()
    metrics = run_mapper_eval(args, train_rows, test_rows)
    total_eval_time_sec = time.perf_counter() - eval_t0
    llm_predictions_export: Dict[str, Any] = {}
    if args.llm_predictions_out_path:
        if args.mapper not in ("llm", "all"):
            raise ValueError("--llm_predictions_out_path requires --mapper llm or --mapper all.")
        if args.mapper == "llm":
            if args.llm_mode == "finetune":
                model_for_predictions = str(
                    metrics.get("compute", {}).get("finetuned_checkpoint_dir", args.llm_model_name)
                )
            else:
                model_for_predictions = args.llm_model_name
        else:
            if args.llm_mode == "finetune":
                model_for_predictions = str(
                    metrics.get("llm", {}).get("compute", {}).get("finetuned_checkpoint_dir", args.llm_model_name)
                )
            else:
                model_for_predictions = args.llm_model_name
        llm_predictions_export = export_llm_predictions(
            test_rows=test_rows,
            model_name=model_for_predictions,
            mask_letters=args.mask_letters,
            mask_choices=args.mask_choices,
            out_path=args.llm_predictions_out_path,
        )
        llm_predictions_export["model_name"] = model_for_predictions

    payload = {
        "mapper": args.mapper,
        "csv_path": args.csv_path,
        "original_n_rows": int(original_n_rows),
        "n_rows": int(len(rows)),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "seeds": [int(s) for s in seeds],
        "exclude_certainty_levels": excluded_levels,
        "balance_certainty_levels": bool(args.balance_certainty_levels),
        "stratify_mode_requested": args.stratify_mode,
        "stratify_mode_used": used_stratify_mode,
        "split_note": split_note,
        "mask_letters": args.mask_letters,
        "mask_choices": args.mask_choices,
        "llm_mode": args.llm_mode,
        "llm_model_name": args.llm_model_name,
        "llm_batch_size": args.llm_batch_size,
        "llm_learning_rate": args.llm_learning_rate,
        "llm_num_train_epochs": args.llm_num_train_epochs,
        "similarity_model_name": args.similarity_model_name,
        "use_similarity_instruction": not args.disable_similarity_instruction,
        "certainty_instruction": args.certainty_instruction,
        "allow_discrete_fallback": args.allow_discrete_fallback,
        "total_eval_time_sec": float(total_eval_time_sec),
        "metrics": metrics,
        "llm_predictions_export": llm_predictions_export,
    }

    out = Path(args.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
