"""
data/loader.py — GlobalMMLU loading and preprocessing.

GlobalMMLU on HuggingFace: "CohereForAI/Global-MMLU"
Each row has: question, choices, answer (index 0-3), subject, language
"""

import csv
from functools import lru_cache
from datasets import load_dataset
from config import LANGUAGES, MAX_SAMPLES_PER_LANGUAGE
from data.huggingface import download_dataset_file


def load_globalmmlu(
    languages=None,
    max_samples=None,
    split="test",
    strict_test_only=True,
    enforce_same_questions=True,
):
    """
    Load GlobalMMLU for the given languages.

    Returns a dict: { language_code -> list of dicts }
    Each dict has keys: question, choices (list[str]), answer_idx (int),
                        answer_text (str), subject, language,
                        sample_id, is_augmented_annotated

    If enforce_same_questions=True, all returned language lists are aligned
    to the exact same sample_id set and order.
    """
    languages = languages or LANGUAGES
    max_samples = max_samples or MAX_SAMPLES_PER_LANGUAGE
    data = {}
    annotation_markers = _load_augmented_annotation_markers()

    for lang in languages:
        try:
            ds = load_dataset(
                "CohereForAI/Global-MMLU",
                lang,
                split=split,
            )
            if max_samples:
                ds = ds.select(range(min(max_samples, len(ds))))

            lang_markers = annotation_markers.get(
                lang,
                {
                    "sample_ids": frozenset(),
                    "subject_question_pairs": frozenset(),
                    "sample_id_to_augmented_answer": {},
                    "subject_question_to_augmented_answer": {},
                },
            )
            formatted_rows = []
            excluded_for_test = 0

            for row in ds:
                item = _format_row(row)
                item["is_augmented_annotated"] = _is_augmented_annotated(
                    item, lang_markers
                )
                item["augmented_answer"] = _get_augmented_answer(item, lang_markers)
                if strict_test_only and item["is_augmented_annotated"]:
                    excluded_for_test += 1
                    continue
                formatted_rows.append(item)

            data[lang] = formatted_rows
            if strict_test_only:
                print(
                    f"  [{lang}] Loaded {len(data[lang])} samples "
                    f"(excluded {excluded_for_test} augmented/annotated)"
                )
            else:
                print(f"  [{lang}] Loaded {len(data[lang])} samples")
        except Exception as e:
            print(f"  [{lang}] Failed to load: {e}")

    if enforce_same_questions:
        data = _align_languages_by_sample_id(data, languages)

    return data


def _format_row(row):
    """Normalise a GlobalMMLU row into a clean dict."""
    choices = [row[f"option_{c}"] for c in ["a", "b", "c", "d"]]
    answer_idx = ord(row["answer"].strip().upper()) - ord("A")  # 'A'->0 … 'D'->3
    sample_id = (
        row.get("sample_id")
        or row.get("id")
        or row.get("question_id")
        or row.get("item_id")
        or ""
    )
    return {
        "question": row["question"],
        "choices": choices,
        "answer_idx": answer_idx,
        "answer_text": choices[answer_idx],
        "subject": row.get("subject", ""),
        "language": row.get("language", ""),
        "sample_id": sample_id,
    }


def format_mcq(item):
    """Return a formatted multiple-choice string for a question."""
    options = "\n".join(
        f"  {chr(65+i)}. {c}" for i, c in enumerate(item["choices"])
    )
    return f"{item['question']}\n{options}"


@lru_cache(maxsize=1)
def _load_augmented_annotation_markers():
    """
    Load marker sets from the published item-level annotation table.

    Returns:
        dict[lang] -> {
            "sample_ids": frozenset[str],
            "subject_question_pairs": frozenset[(subject, question_norm)]
        }
    """
    csv_path = download_dataset_file("annotation_details.csv")
    markers = {}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lang = (row.get("language_code") or "").strip()
            if not lang:
                continue
            entry = markers.setdefault(
                lang,
                {
                    "sample_ids": set(),
                    "subject_question_pairs": set(),
                    "sample_id_to_augmented_answer": {},
                    "subject_question_to_augmented_answer": {},
                },
            )
            sample_id = (row.get("item_id") or "").strip()
            llm_answer = (row.get("llm_answer_expression") or "").strip()
            if sample_id:
                entry["sample_ids"].add(sample_id)
                if llm_answer:
                    entry["sample_id_to_augmented_answer"][sample_id] = llm_answer

    return {
        lang: {
            "sample_ids": frozenset(values["sample_ids"]),
            "subject_question_pairs": frozenset(values["subject_question_pairs"]),
            "sample_id_to_augmented_answer": dict(
                values["sample_id_to_augmented_answer"]
            ),
            "subject_question_to_augmented_answer": dict(
                values["subject_question_to_augmented_answer"]
            ),
        }
        for lang, values in markers.items()
    }


def _is_augmented_annotated(item, lang_markers):
    """Check if a loaded item belongs to the augmented/manual set."""
    sample_id = str(item.get("sample_id", "")).strip()
    if sample_id and sample_id in lang_markers["sample_ids"]:
        return True

    subject = str(item.get("subject", "")).strip()
    question = _normalise_text(item.get("question", ""))
    return (subject, question) in lang_markers["subject_question_pairs"]


def _get_augmented_answer(item, lang_markers):
    """
    Return the annotated/augmented confidence phrase (LLM_Answer), if available.
    """
    sample_id = str(item.get("sample_id", "")).strip()
    if sample_id:
        ans = lang_markers["sample_id_to_augmented_answer"].get(sample_id)
        if ans:
            return ans

    subject = str(item.get("subject", "")).strip()
    question = _normalise_text(item.get("question", ""))
    return lang_markers["subject_question_to_augmented_answer"].get(
        (subject, question),
        "",
    )


def _normalise_text(text):
    """Collapse whitespace to support robust exact-text matching."""
    return " ".join(str(text).split())


def _align_languages_by_sample_id(data, languages):
    """
    Align all language splits to the same sample_id set and order.

    Raises ValueError when strict cross-language alignment cannot be guaranteed.
    """
    active_languages = [lang for lang in languages if lang in data]
    if len(active_languages) <= 1:
        return data

    sample_ids_by_lang = {}
    rows_by_lang = {}

    for lang in active_languages:
        rows = data.get(lang, [])
        by_id = {}
        missing_ids = 0
        duplicate_ids = set()

        for row in rows:
            sid = str(row.get("sample_id", "")).strip()
            if not sid:
                missing_ids += 1
                continue
            if sid in by_id:
                duplicate_ids.add(sid)
                continue
            by_id[sid] = row

        if missing_ids:
            raise ValueError(
                f"[loader] Cannot enforce same questions: "
                f"{missing_ids} rows without sample_id in language '{lang}'."
            )
        if duplicate_ids:
            raise ValueError(
                f"[loader] Cannot enforce same questions: "
                f"{len(duplicate_ids)} duplicate sample_id values in language '{lang}'."
            )
        if not by_id:
            raise ValueError(
                f"[loader] Cannot enforce same questions: no sample_id rows in language '{lang}'."
            )

        rows_by_lang[lang] = by_id
        sample_ids_by_lang[lang] = set(by_id.keys())

    reference_lang = active_languages[0]
    shared_ids = set(sample_ids_by_lang[reference_lang])
    for lang in active_languages[1:]:
        shared_ids &= sample_ids_by_lang[lang]

    if not shared_ids:
        raise ValueError(
            "[loader] Cannot enforce same questions: no shared sample_id values across languages."
        )

    ordered_shared_ids = [
        sid for sid in rows_by_lang[reference_lang].keys() if sid in shared_ids
    ]

    aligned_data = dict(data)
    for lang in active_languages:
        aligned_data[lang] = [rows_by_lang[lang][sid] for sid in ordered_shared_ids]

    print(
        f"  [loader] Enforced shared questions across languages: "
        f"{len(ordered_shared_ids)} shared sample_id values"
    )
    return aligned_data
