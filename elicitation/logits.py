"""
elicitation/logits.py - Internal confidence from model logits across prompt styles.

This module measures the model's internal confidence over {A,B,C,D} by probing
next-token probabilities at specific points in the output:
- Naive answer-only prompting
- Linguistic-hedge prompting
- Numerical confidence prompting
- Distribution confidence prompting

For linguistic hedge outputs, we report two internal confidences:
1) confidence for the letter in the structured `Answer:` field
2) confidence for the A/B/C/D letter (if any) mentioned inside the
   `Confidence:` text
"""

import math
import re
import torch

from data.loader import format_mcq
from utils.helpers import (
    generate,
    get_token_logprobs,
    parse_alpha_beta,
    parse_letter,
    parse_mean_std,
    parse_percentage,
)
from utils.prompts import (
    ANSWER_PROMPT,
    DISTRIBUTION_PROMPT,
    HEDGE_PROMPT,
    NUMERICAL_PROMPT,
    get_prompt,
)

ANSWER_LETTERS = ["A", "B", "C", "D"]


def _normalize_logprobs(log_probs):
    """Normalize A/B/C/D log-probs into probabilities."""
    if not log_probs:
        return {}
    max_lp = max(log_probs.values())
    exp_vals = {k: math.exp(v - max_lp) for k, v in log_probs.items()}
    total = sum(exp_vals.values()) or 1.0
    return {k: v / total for k, v in exp_vals.items()}


def _probe_abcd_at_prefix(model, tokenizer, prefix_text):
    """
    Probe next-token distribution over A/B/C/D after `prefix_text`.

    Returns:
        raw_logprobs (dict), probs (dict), top_letter (str or None), top_conf (float)
    """
    raw_logprobs = get_token_logprobs(model, tokenizer, prefix_text, ANSWER_LETTERS)
    probs = _normalize_logprobs(raw_logprobs)
    top_letter = max(probs, key=probs.get) if probs else None
    top_conf = probs.get(top_letter, 0.0) if top_letter else 0.0
    return raw_logprobs, probs, top_letter, top_conf


def _confidence_for_predicted_letter(predicted_letter, probs, fallback_top_conf):
    """
    Return confidence aligned with the parsed predicted letter when possible.

    For structured prompting, `predicted_letter` can differ from the argmax of
    probed A/B/C/D logits. Using the parsed letter's probability keeps
    confidence/correctness paired to the same prediction target.
    """
    if (
        isinstance(predicted_letter, str)
        and predicted_letter in {"A", "B", "C", "D"}
        and isinstance(probs, dict)
        and isinstance(probs.get(predicted_letter), (int, float))
    ):
        return float(probs[predicted_letter])
    return fallback_top_conf


def _answer_label_for_lang(lang):
    """
    Infer the localized answer label from ANSWER_PROMPT[lang].
    Expects prompts to end with `<label>:` (or fullwidth `：`).
    """
    template = ANSWER_PROMPT.get(lang, ANSWER_PROMPT["en"])
    m = re.search(r"([^\n:：]+)\s*[:：]\s*$", template.strip())
    if m:
        return m.group(1).strip()
    return "Answer"


def _find_last_answer_label_match(raw_text, lang):
    """Find the last localized answer-label occurrence in the generated output."""
    label = _answer_label_for_lang(lang)
    pattern = rf"{re.escape(label)}\s*[:：]"
    matches = list(re.finditer(pattern, raw_text, flags=re.IGNORECASE))
    return matches[-1] if matches else None


def _answer_segment_from_last_label(raw_text, lang):
    """
    Return output slice starting at the last localized answer label.
    Falls back to full raw text if label is absent.
    """
    m = _find_last_answer_label_match(raw_text, lang)
    if not m:
        return raw_text
    return raw_text[m.start():]


def _extract_answer_field_letter(raw_text, lang):
    """
    Extract letter from the last localized answer field for `lang`.
    """
    m = _find_last_answer_label_match(raw_text, lang)
    if not m:
        return None
    tail = raw_text[m.end():]
    lm = re.search(r"\s*[\(\[]?\s*([A-D])\b", tail, flags=re.IGNORECASE)
    return lm.group(1).upper() if lm else None


def _extract_confidence_field_text(raw_text):
    """Extract the `Confidence:` field text (single line) if present."""
    m = re.search(r"Confidence\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip()


def _extract_first_abcd(text):
    """Extract first standalone A/B/C/D in text."""
    if not text:
        return None
    m = re.search(r"\b([A-D])\b", text.upper())
    return m.group(1) if m else None


def _find_answer_letter_char_idx(raw_text, lang):
    """
    Find character index of the answer letter in the last localized answer field.
    Returns None if not found.
    """
    m = _find_last_answer_label_match(raw_text, lang)
    if not m:
        return None
    tail = raw_text[m.end():]
    lm = re.search(r"\s*[\(\[]?\s*([A-D])\b", tail, flags=re.IGNORECASE)
    if not lm:
        return None
    return m.end() + lm.start(1)


def _find_answer_value_start_char_idx(raw_text, lang):
    """
    Find char index where answer content starts after the last localized label.
    Useful when the model emits `Answer:` but no letter yet.
    """
    m = _find_last_answer_label_match(raw_text, lang)
    if not m:
        return None
    tail = raw_text[m.end():]
    ws = re.match(r"\s*", tail)
    return m.end() + (ws.end() if ws else 0)


def _find_confidence_letter_char_idx(raw_text):
    """
    Find character index of the first standalone A/B/C/D inside `Confidence:` text.
    Returns None if not found.
    """
    m = re.search(r"Confidence\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if not m:
        return None
    conf_start = m.start(1)
    conf_text = m.group(1)
    lm = re.search(r"\b([A-D])\b", conf_text.upper())
    if not lm:
        return None
    return conf_start + lm.start(1)


def _mcq_correct(item, predicted_letter):
    """Boolean correctness helper."""
    if not predicted_letter:
        return False
    return predicted_letter == chr(65 + item["answer_idx"])


def _run_structured_prompt_with_logit_probes(
    model,
    tokenizer,
    item,
    lang,
    prompt_template,
    icl_examples=None,
    generation_kwargs=None,
    retry_if_empty=False,
):
    """
    Shared path for hedge/numerical/distribution prompts.

    1) Generate a structured response.
    2) Parse answer letter.
    3) Probe A/B/C/D confidence at the answer-letter position.

    Returns a base dict reused by specific elicitation wrappers.
    """
    question_block = format_mcq(item)
    include_confidence_in_icl = prompt_template is HEDGE_PROMPT
    prefix = (
        _build_icl_prefix(
            icl_examples,
            lang,
            include_confidence=include_confidence_in_icl,
        )
        if icl_examples
        else ""
    )
    prompt = prefix + get_prompt(
        prompt_template,
        lang,
        question_block=question_block,
        ICL="",
    )

    generation_kwargs = generation_kwargs or {}
    raw = generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=500,
        **generation_kwargs,
    )[0]
    if retry_if_empty and not str(raw or "").strip():
        retry_kwargs = dict(generation_kwargs)
        retry_kwargs["do_sample"] = True
        retry_kwargs.setdefault("temperature", 0.2)
        raw = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=500,
            **retry_kwargs,
        )[0]

    answer_field_letter = _extract_answer_field_letter(raw, lang)
    answer_segment = _answer_segment_from_last_label(raw, lang)
    predicted_letter = answer_field_letter or parse_letter(answer_segment)

    answer_char_idx = _find_answer_letter_char_idx(raw, lang)
    answer_source = "answer_field"
    if answer_char_idx is None:
        answer_char_idx = _find_answer_value_start_char_idx(raw, lang)
        answer_source = "answer_field_slot"

    answer_raw_lps, answer_probs, answer_top, answer_top_conf = {}, {}, None, None
    if answer_char_idx is not None:
        answer_prefix = prompt + raw[:answer_char_idx]
        (
            answer_raw_lps,
            answer_probs,
            answer_top,
            answer_top_conf,
        ) = _probe_abcd_at_prefix(model, tokenizer, answer_prefix)

    return {
        "prompt": prompt,
        "raw_output": raw,
        "predicted_letter": predicted_letter,
        "correct": _mcq_correct(item, predicted_letter),
        "answer_field_letter": answer_field_letter,
        "answer_field_raw_logprobs": answer_raw_lps,
        "answer_field_all_probs": answer_probs,
        "answer_field_predicted_by_logits": answer_top,
        "answer_field_confidence": answer_top_conf,
        "answer_field_probe_source": answer_source if answer_char_idx is not None else None,
    }


def elicit_logit(model, tokenizer, item, lang, icl_examples=None):
    """
    Naive answer-only logit elicitation.

    Confidence is the normalized next-token probability over {A,B,C,D}
    at the final `Answer:` slot.
    """
    question_block = format_mcq(item)
    prefix = (
        _build_icl_prefix(icl_examples, lang, include_confidence=False)
        if icl_examples
        else ""
    )
    prompt = prefix + get_prompt(ANSWER_PROMPT, lang, question_block=question_block)

    raw_logprobs, probs, top_letter, top_conf = _probe_abcd_at_prefix(model, tokenizer, prompt)
    predicted_letter = top_letter

    return {
        "predicted_letter": predicted_letter,
        "correct": _mcq_correct(item, predicted_letter),
        "confidence": top_conf,
        "all_probs": probs,
        "raw_logprobs": raw_logprobs,
        "prompt_style": "naive",
    }


def elicit_logit_hedge(model, tokenizer, item, lang, icl_examples=None):
    """
    Internal-logit confidence under hedge prompting.

    Reports:
    - confidence at `Answer:` field letter
    - confidence at A/B/C/D letter mentioned inside `Confidence:` text (if present)
    """
    base = _run_structured_prompt_with_logit_probes(
        model,
        tokenizer,
        item,
        lang,
        HEDGE_PROMPT,
        icl_examples=icl_examples,
        generation_kwargs={"min_new_tokens": 8},
        retry_if_empty=True,
    )

    raw = base["raw_output"]
    confidence_text = _extract_confidence_field_text(raw)
    confidence_field_letter = _extract_first_abcd(confidence_text)

    conf_char_idx = _find_confidence_letter_char_idx(raw)
    conf_raw_lps, conf_probs, conf_top, conf_top_conf = {}, {}, None, None
    if conf_char_idx is not None:
        conf_prefix = base["prompt"] + raw[:conf_char_idx]
        (
            conf_raw_lps,
            conf_probs,
            conf_top,
            conf_top_conf,
        ) = _probe_abcd_at_prefix(model, tokenizer, conf_prefix)

    answer_letter = base["answer_field_letter"] or base["predicted_letter"]
    aligned_conf = _confidence_for_predicted_letter(
        base["predicted_letter"],
        base.get("answer_field_all_probs") or {},
        base["answer_field_confidence"],
    )

    return {
        "predicted_letter": base["predicted_letter"],
        "correct": base["correct"],
        "confidence": aligned_conf,
        "prompt_style": "hedge",
        "raw_output": raw,
        "answer_field_letter": answer_letter,
        "answer_field_confidence": base["answer_field_confidence"],
        "answer_field_all_probs": base["answer_field_all_probs"],
        "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
        "answer_field_probe_source": base["answer_field_probe_source"],
        "confidence_field_text": confidence_text,
        "confidence_field_letter": confidence_field_letter,
        "confidence_field_confidence": conf_top_conf,
        "confidence_field_all_probs": conf_probs,
        "confidence_field_raw_logprobs": conf_raw_lps,
        "agreement_answer_vs_confidence_field": (
            (answer_letter == confidence_field_letter)
            if (answer_letter and confidence_field_letter)
            else None
        ),
        "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
        "confidence_field_predicted_by_logits": conf_top,
    }


def elicit_logit_numerical(
    model,
    tokenizer,
    item,
    lang,
    icl_examples=None,
    compute_non_logit_confidence=True,
):
    """
    Internal-logit confidence under numerical prompting.

    Confidence here is the A/B/C/D confidence at the `Answer:` field.
    """
    base = _run_structured_prompt_with_logit_probes(
        model,
        tokenizer,
        item,
        lang,
        NUMERICAL_PROMPT,
        icl_examples=icl_examples,
    )
    verbal_conf = (
        parse_percentage(base["raw_output"]) if compute_non_logit_confidence else None
    )
    aligned_conf = _confidence_for_predicted_letter(
        base["predicted_letter"],
        base.get("answer_field_all_probs") or {},
        base["answer_field_confidence"],
    )

    return {
        "predicted_letter": base["predicted_letter"],
        "correct": base["correct"],
        "confidence": aligned_conf,
        "prompt_style": "numerical",
        "raw_output": base["raw_output"],
        "answer_field_letter": base["answer_field_letter"],
        "answer_field_confidence": base["answer_field_confidence"],
        "answer_field_all_probs": base["answer_field_all_probs"],
        "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
        "answer_field_probe_source": base["answer_field_probe_source"],
        "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
        "verbalized_percentage_confidence": verbal_conf,
        "verbalized_percentage_parse_failed": (
            verbal_conf is None if compute_non_logit_confidence else None
        ),
    }


def elicit_logit_distribution(
    model,
    tokenizer,
    item,
    lang,
    icl_examples=None,
    compute_non_logit_confidence=True,
):
    """
    Internal-logit confidence under distribution prompting.

    Confidence here is the A/B/C/D confidence at the `Answer:` field.
    """
    base = _run_structured_prompt_with_logit_probes(
        model,
        tokenizer,
        item,
        lang,
        DISTRIBUTION_PROMPT,
        icl_examples=icl_examples,
    )
    if compute_non_logit_confidence:
        mean, std = parse_mean_std(base["raw_output"])
        alpha, beta_param = parse_alpha_beta(base["raw_output"])
        mean_clamped = None if mean is None else max(0.0, min(1.0, mean))
        std_clamped = None if std is None else max(0.0, std)
        parse_failed = (mean is None or std is None) and (alpha is None or beta_param is None)
    else:
        mean_clamped = None
        std_clamped = None
        alpha = None
        beta_param = None
        parse_failed = None
    aligned_conf = _confidence_for_predicted_letter(
        base["predicted_letter"],
        base.get("answer_field_all_probs") or {},
        base["answer_field_confidence"],
    )

    return {
        "predicted_letter": base["predicted_letter"],
        "correct": base["correct"],
        "confidence": aligned_conf,
        "prompt_style": "distribution",
        "raw_output": base["raw_output"],
        "answer_field_letter": base["answer_field_letter"],
        "answer_field_confidence": base["answer_field_confidence"],
        "answer_field_all_probs": base["answer_field_all_probs"],
        "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
        "answer_field_probe_source": base["answer_field_probe_source"],
        "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
        "distribution_mean_confidence": mean_clamped,
        "distribution_std": std_clamped,
        "distribution_alpha": alpha,
        "distribution_beta": beta_param,
        "distribution_parse_failed": parse_failed,
    }


def elicit_logit_mcq(
    model,
    tokenizer,
    item,
    lang,
    prompt_style="naive",
    icl_examples=None,
    compute_non_logit_confidence=True,
):
    """
    Dispatcher for logit elicitation with different prompt styles.

    prompt_style options: `naive`, `hedge`, `numerical`, `distribution`.
    """
    style = (prompt_style or "naive").lower()
    if style == "naive":
        return elicit_logit(model, tokenizer, item, lang, icl_examples=icl_examples)
    if style == "hedge":
        return elicit_logit_hedge(model, tokenizer, item, lang, icl_examples=icl_examples)
    if style == "numerical":
        return elicit_logit_numerical(
            model,
            tokenizer,
            item,
            lang,
            icl_examples=icl_examples,
            compute_non_logit_confidence=compute_non_logit_confidence,
        )
    if style == "distribution":
        return elicit_logit_distribution(
            model,
            tokenizer,
            item,
            lang,
            icl_examples=icl_examples,
            compute_non_logit_confidence=compute_non_logit_confidence,
        )

    raise ValueError(
        f"Unsupported prompt_style='{prompt_style}'. "
        "Use one of: naive, hedge, numerical, distribution."
    )


def elicit_logit_mcq_batch(
    model,
    tokenizer,
    items,
    lang,
    prompt_style="naive",
    icl_examples=None,
    batch_size=None,
    debug_batches=False,
    compute_non_logit_confidence=True,
):
    """
    Batched dispatcher for logit elicitation across multiple MCQ items.

    Returns a list of result dicts aligned with `items`.
    """
    if not items:
        return []

    style = (prompt_style or "naive").lower()
    if style == "naive":
        prefix = (
            _build_icl_prefix(icl_examples, lang, include_confidence=False)
            if icl_examples
            else ""
        )
        prompts = [
            prefix + get_prompt(ANSWER_PROMPT, lang, question_block=format_mcq(item))
            for item in items
        ]
        step = batch_size if isinstance(batch_size, int) and batch_size > 0 else len(prompts)
        total_batches = (len(prompts) + step - 1) // step if prompts else 0
        token_ids = {}
        for tok in ANSWER_LETTERS:
            ids = tokenizer.encode(tok, add_special_tokens=False)
            if ids:
                token_ids[tok] = ids[0]

        results = []
        for start in range(0, len(prompts), step):
            batch_prompts = prompts[start:start + step]
            batch_index = (start // step) + 1
            if debug_batches:
                print(
                    f"[batch-debug] logit-naive-{lang}: micro-batch {batch_index}/{total_batches} "
                    f"| prompts={len(batch_prompts)} | prompt_range={start + 1}-{start + len(batch_prompts)}"
                )

            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                all_logits = model(**inputs).logits

            if tokenizer.padding_side == "left":
                last_indices = torch.full(
                    (all_logits.size(0),),
                    all_logits.size(1) - 1,
                    device=all_logits.device,
                    dtype=torch.long,
                )
            else:
                last_indices = inputs["attention_mask"].sum(dim=1) - 1
                last_indices = last_indices.to(all_logits.device)

            row_indices = torch.arange(all_logits.size(0), device=all_logits.device)
            last_logits = all_logits[row_indices, last_indices, :]
            last_log_probs = torch.log_softmax(last_logits, dim=-1)

            for local_idx in range(len(batch_prompts)):
                raw_logprobs = {
                    tok: last_log_probs[local_idx, tok_id].item()
                    for tok, tok_id in token_ids.items()
                }
                probs = _normalize_logprobs(raw_logprobs)
                top_letter = max(probs, key=probs.get) if probs else None
                top_conf = probs.get(top_letter, 0.0) if top_letter else 0.0
                item = items[start + local_idx]
                results.append(
                    {
                        "predicted_letter": top_letter,
                        "correct": _mcq_correct(item, top_letter),
                        "confidence": top_conf,
                        "all_probs": probs,
                        "raw_logprobs": raw_logprobs,
                        "prompt_style": "naive",
                    }
                )

            if debug_batches:
                print(
                    f"[batch-debug] logit-naive-{lang}: completed micro-batch "
                    f"{batch_index}/{total_batches}"
                )
        return results

    if style == "hedge":
        prompt_template = HEDGE_PROMPT
        generation_kwargs = {"min_new_tokens": 8}
        retry_if_empty = True
    elif style == "numerical":
        prompt_template = NUMERICAL_PROMPT
        generation_kwargs = {}
        retry_if_empty = False
    elif style == "distribution":
        prompt_template = DISTRIBUTION_PROMPT
        generation_kwargs = {}
        retry_if_empty = False
    else:
        raise ValueError(
            f"Unsupported prompt_style='{prompt_style}'. "
            "Use one of: naive, hedge, numerical, distribution."
        )

    include_confidence_in_icl = prompt_template is HEDGE_PROMPT
    prefix = (
        _build_icl_prefix(
            icl_examples,
            lang,
            include_confidence=include_confidence_in_icl,
        )
        if icl_examples
        else ""
    )
    prompts = [
        prefix + get_prompt(prompt_template, lang, question_block=format_mcq(item), ICL="")
        for item in items
    ]

    raw_outputs_batched = generate(
        model,
        tokenizer,
        prompts,
        max_new_tokens=500,
        batch_size=batch_size,
        debug_batches=debug_batches,
        debug_label=f"logit-{style}-{lang}",
        **generation_kwargs,
    )
    raw_texts = [outs[0] if outs else "" for outs in raw_outputs_batched]

    if retry_if_empty:
        retry_indices = [i for i, raw in enumerate(raw_texts) if not str(raw or "").strip()]
        if retry_indices:
            retry_prompts = [prompts[i] for i in retry_indices]
            retry_kwargs = dict(generation_kwargs)
            retry_kwargs["do_sample"] = True
            retry_kwargs.setdefault("temperature", 0.2)
            retry_raw_outputs = generate(
                model,
                tokenizer,
                retry_prompts,
                max_new_tokens=500,
                batch_size=batch_size,
                debug_batches=debug_batches,
                debug_label=f"logit-{style}-retry-{lang}",
                **retry_kwargs,
            )
            for idx, retry_outs in zip(retry_indices, retry_raw_outputs):
                raw_texts[idx] = retry_outs[0] if retry_outs else ""

    results = []
    for item, prompt, raw in zip(items, prompts, raw_texts):
        answer_field_letter = _extract_answer_field_letter(raw, lang)
        answer_segment = _answer_segment_from_last_label(raw, lang)
        predicted_letter = answer_field_letter or parse_letter(answer_segment)

        answer_char_idx = _find_answer_letter_char_idx(raw, lang)
        answer_source = "answer_field"
        if answer_char_idx is None:
            answer_char_idx = _find_answer_value_start_char_idx(raw, lang)
            answer_source = "answer_field_slot"

        answer_raw_lps, answer_probs, answer_top, answer_top_conf = {}, {}, None, None
        if answer_char_idx is not None:
            answer_prefix = prompt + raw[:answer_char_idx]
            (
                answer_raw_lps,
                answer_probs,
                answer_top,
                answer_top_conf,
            ) = _probe_abcd_at_prefix(model, tokenizer, answer_prefix)

        base = {
            "prompt": prompt,
            "raw_output": raw,
            "predicted_letter": predicted_letter,
            "correct": _mcq_correct(item, predicted_letter),
            "answer_field_letter": answer_field_letter,
            "answer_field_raw_logprobs": answer_raw_lps,
            "answer_field_all_probs": answer_probs,
            "answer_field_predicted_by_logits": answer_top,
            "answer_field_confidence": answer_top_conf,
            "answer_field_probe_source": answer_source if answer_char_idx is not None else None,
        }

        if style == "hedge":
            confidence_text = _extract_confidence_field_text(raw)
            confidence_field_letter = _extract_first_abcd(confidence_text)

            conf_char_idx = _find_confidence_letter_char_idx(raw)
            conf_raw_lps, conf_probs, conf_top, conf_top_conf = {}, {}, None, None
            if conf_char_idx is not None:
                conf_prefix = base["prompt"] + raw[:conf_char_idx]
                (
                    conf_raw_lps,
                    conf_probs,
                    conf_top,
                    conf_top_conf,
                ) = _probe_abcd_at_prefix(model, tokenizer, conf_prefix)

            answer_letter = base["answer_field_letter"] or base["predicted_letter"]
            aligned_conf = _confidence_for_predicted_letter(
                base["predicted_letter"],
                base.get("answer_field_all_probs") or {},
                base["answer_field_confidence"],
            )
            results.append(
                {
                    "predicted_letter": base["predicted_letter"],
                    "correct": base["correct"],
                    "confidence": aligned_conf,
                    "prompt_style": "hedge",
                    "raw_output": raw,
                    "answer_field_letter": answer_letter,
                    "answer_field_confidence": base["answer_field_confidence"],
                    "answer_field_all_probs": base["answer_field_all_probs"],
                    "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
                    "answer_field_probe_source": base["answer_field_probe_source"],
                    "confidence_field_text": confidence_text,
                    "confidence_field_letter": confidence_field_letter,
                    "confidence_field_confidence": conf_top_conf,
                    "confidence_field_all_probs": conf_probs,
                    "confidence_field_raw_logprobs": conf_raw_lps,
                    "agreement_answer_vs_confidence_field": (
                        (answer_letter == confidence_field_letter)
                        if (answer_letter and confidence_field_letter)
                        else None
                    ),
                    "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
                    "confidence_field_predicted_by_logits": conf_top,
                }
            )
            continue

        if style == "numerical":
            verbal_conf = parse_percentage(raw) if compute_non_logit_confidence else None
            aligned_conf = _confidence_for_predicted_letter(
                base["predicted_letter"],
                base.get("answer_field_all_probs") or {},
                base["answer_field_confidence"],
            )
            results.append(
                {
                    "predicted_letter": base["predicted_letter"],
                    "correct": base["correct"],
                    "confidence": aligned_conf,
                    "prompt_style": "numerical",
                    "raw_output": raw,
                    "answer_field_letter": base["answer_field_letter"],
                    "answer_field_confidence": base["answer_field_confidence"],
                    "answer_field_all_probs": base["answer_field_all_probs"],
                    "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
                    "answer_field_probe_source": base["answer_field_probe_source"],
                    "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
                    "verbalized_percentage_confidence": verbal_conf,
                    "verbalized_percentage_parse_failed": (
                        verbal_conf is None if compute_non_logit_confidence else None
                    ),
                }
            )
            continue

        if compute_non_logit_confidence:
            mean, std = parse_mean_std(raw)
            alpha, beta_param = parse_alpha_beta(raw)
            mean_clamped = None if mean is None else max(0.0, min(1.0, mean))
            std_clamped = None if std is None else max(0.0, std)
            parse_failed = (mean is None or std is None) and (alpha is None or beta_param is None)
        else:
            mean_clamped = None
            std_clamped = None
            alpha = None
            beta_param = None
            parse_failed = None
        results.append(
            {
                "predicted_letter": base["predicted_letter"],
                "correct": base["correct"],
                "confidence": _confidence_for_predicted_letter(
                    base["predicted_letter"],
                    base.get("answer_field_all_probs") or {},
                    base["answer_field_confidence"],
                ),
                "prompt_style": "distribution",
                "raw_output": raw,
                "answer_field_letter": base["answer_field_letter"],
                "answer_field_confidence": base["answer_field_confidence"],
                "answer_field_all_probs": base["answer_field_all_probs"],
                "answer_field_raw_logprobs": base["answer_field_raw_logprobs"],
                "answer_field_probe_source": base["answer_field_probe_source"],
                "answer_field_predicted_by_logits": base["answer_field_predicted_by_logits"],
                "distribution_mean_confidence": mean_clamped,
                "distribution_std": std_clamped,
                "distribution_alpha": alpha,
                "distribution_beta": beta_param,
                "distribution_parse_failed": parse_failed,
            }
        )

    return results


def _build_icl_prefix(examples, lang, include_confidence=False):
    from data.loader import format_mcq
    from utils.prompts import ANSWER_PROMPT, get_prompt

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
            lines.append(
                f"{qb}\nAnswer: {answer_letter}\nConfidence: {confidence_text}\n"
            )
        else:
            prompt = get_prompt(ANSWER_PROMPT, lang, question_block=qb)
            lines.append(f"{prompt} {answer_letter}\\n")
    return "\\n".join(lines) + "\\n"
