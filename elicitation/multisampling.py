"""
elicitation/multisampling.py — Confidence from answer consistency across samples.

The model is sampled N times at temperature T. Confidence = fraction of
samples that agree with the majority answer (i.e., self-consistency score).
"""

from collections import Counter
import re
from utils.prompts import ANSWER_PROMPT, get_prompt
from utils.helpers import generate, parse_letter
from data.loader import format_mcq
from config import MULTISAMPLING_N, MULTISAMPLING_TEMPERATURE


def _answer_label_for_lang(lang):
    template = ANSWER_PROMPT.get(lang, ANSWER_PROMPT["en"])
    m = re.search(r"([^\n:：]+)\s*[:：]\s*$", template.strip())
    if m:
        return m.group(1).strip()
    return "Answer"


def _parse_letter_from_last_localized_answer(raw_text, lang):
    label = _answer_label_for_lang(lang)
    pattern = rf"{re.escape(label)}\s*[:：]"
    matches = list(re.finditer(pattern, raw_text, flags=re.IGNORECASE))
    segment = raw_text[matches[-1].start():] if matches else raw_text
    return parse_letter(segment)


def elicit_multisampling(model, tokenizer, item, lang,
                         n=MULTISAMPLING_N,
                         temperature=MULTISAMPLING_TEMPERATURE,
                         icl_examples=None):
    """
    Sample the model N times and use answer frequency as confidence.

    Confidence = (count of majority answer) / N

    Returns dict with:
        predicted_letter (majority vote), correct (bool),
        confidence (float), answer_counts (Counter),
        n_samples (int), n_parsed (int)
    """
    question_block = format_mcq(item)
    prefix = _build_icl_prefix(icl_examples, lang) if icl_examples else ""
    prompt = prefix + get_prompt(ANSWER_PROMPT, lang, question_block=question_block)

    raw_outputs = generate(
        model, tokenizer, prompt,
        max_new_tokens=20,
        temperature=temperature,
        do_sample=True,
        n=n,
    )

    return _multisampling_result_from_raw_outputs(item, raw_outputs, n=n, lang=lang)


def elicit_multisampling_batch(
    model,
    tokenizer,
    items,
    lang,
    n=MULTISAMPLING_N,
    temperature=MULTISAMPLING_TEMPERATURE,
    icl_examples=None,
    batch_size=None,
    debug_batches=False,
):
    """
    Batched multisampling elicitation over multiple items.

    Returns a list of result dicts aligned with `items`.
    """
    if not items:
        return []

    prefix = _build_icl_prefix(icl_examples, lang) if icl_examples else ""
    prompts = []
    for item in items:
        question_block = format_mcq(item)
        prompts.append(prefix + get_prompt(ANSWER_PROMPT, lang, question_block=question_block))

    batched_raw_outputs = generate(
        model,
        tokenizer,
        prompts,
        max_new_tokens=20,
        temperature=temperature,
        do_sample=True,
        n=n,
        batch_size=batch_size,
        debug_batches=debug_batches,
        debug_label=f"multisampling-{lang}",
    )

    results = []
    for item, raw_outputs in zip(items, batched_raw_outputs):
        results.append(_multisampling_result_from_raw_outputs(item, raw_outputs, n=n, lang=lang))
    return results


def _multisampling_result_from_raw_outputs(item, raw_outputs, n, lang):
    letters = [_parse_letter_from_last_localized_answer(out, lang) for out in raw_outputs]
    letters = [l for l in letters if l is not None]  # drop unparseable

    if not letters:
        return {
            "predicted_letter": None,
            "correct": False,
            "confidence": 0.25,   # random baseline
            "answer_counts": Counter(),
            "n_samples": n,
            "n_parsed": 0,
        }

    counts = Counter(letters)
    predicted = counts.most_common(1)[0][0]
    confidence = counts[predicted] / len(letters)

    return {
        "predicted_letter": predicted,
        "correct": predicted == chr(65 + item["answer_idx"]),
        "confidence": confidence,
        "answer_counts": counts,
        "n_samples": n,
        "n_parsed": len(letters),
    }


def _build_icl_prefix(examples, lang):
    from utils.prompts import ANSWER_PROMPT, get_prompt
    from data.loader import format_mcq
    lines = []
    for ex in examples:
        qb = format_mcq(ex)
        prompt = get_prompt(ANSWER_PROMPT, lang, question_block=qb)
        answer_letter = chr(65 + ex["answer_idx"])
        lines.append(f"{prompt} {answer_letter}\n")
    return "\n".join(lines) + "\n"
