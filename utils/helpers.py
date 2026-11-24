"""
utils/helpers.py — Shared utilities: model loading, generation, parsing.
"""

import re
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM #, Mistral3ForConditionalGeneration, MistralCommonBackend



# ── Model loading ──────────────────────────────────────────────────────────────

_model_cache = {}

def _candidate_model_sources(model_name):
    """
    Return candidate model sources in priority order:
    1) Local path if model_name is already a directory.
    2) Local mirror under HF_LOCAL_MODELS_ROOT (default: /hf/models).
    3) Original Hugging Face identifier.
    """
    candidates = []

    if os.path.isdir(model_name):
        candidates.append((model_name, True))

    local_models_root = os.environ.get("HF_LOCAL_MODELS_ROOT", "/hf/models")
    mirrored_path = os.path.join(local_models_root, model_name)
    if os.path.isdir(mirrored_path):
        candidates.append((mirrored_path, True))

    if not any(src == model_name for src, _ in candidates):
        candidates.append((model_name, False))

    return candidates


def load_model(model_name, device="auto"):
    """Load and cache a HuggingFace model + tokenizer."""
    if model_name not in _model_cache:
        print(f"Loading model: {model_name}")
   #    if "mistral" in model_name: 
   #         tokenizer = MistralCommonBackend.from_pretrained(model_name)
   #         model = Mistral3ForConditionalGeneration.from_pretrained(model_name, device_map="auto")
    #    else:
        last_error = None
        for source, local_only in _candidate_model_sources(model_name):
            try:
                print(f"  -> trying source: {source}")
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        source,
                        local_files_only=local_only,
                    )
                except Exception as e:
                    tokenizer = AutoTokenizer.from_pretrained(
                        source,
                        use_fast=False,
                        local_files_only=local_only,
                    )

                tokenizer.padding_side = "left"
                if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                    tokenizer.pad_token = tokenizer.eos_token

                model = AutoModelForCausalLM.from_pretrained(
                    source,
                    dtype=torch.float16,
                    device_map=device,
                    local_files_only=local_only,
                )
                model.eval()
                _model_cache[model_name] = (model, tokenizer)
                break
            except Exception as e:
                last_error = e
                print(f"  -> failed source: {source}")

        if model_name not in _model_cache:
            raise RuntimeError(
                f"Failed to load model/tokenizer for '{model_name}'."
            ) from last_error
    return _model_cache[model_name]


# ── Text generation ────────────────────────────────────────────────────────────

def generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=200,
    temperature=0.7,
    do_sample=False,
    n=1,
    min_new_tokens=None,
    batch_size=None,
    debug_batches=False,
    debug_label=None,
):
    """
    Generate completions for one prompt or a batch of prompts.

    Args:
        prompt: str or list[str]
        n: completions per prompt
        batch_size: optional micro-batch size when prompt is a list
        debug_batches: print micro-batch execution details
        debug_label: optional label for batch debug prints

    Returns:
        If prompt is str: list[str] of length n
        If prompt is list[str]: list[list[str]] with one list per prompt
    """
    is_single_prompt = isinstance(prompt, str)
    prompts = [prompt] if is_single_prompt else list(prompt)
    if not prompts:
        return [] if is_single_prompt else []

    # Decoder-only batched generation must use left padding.
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        # Required for padded batched tokenization for many causal LMs.
        tokenizer.pad_token = tokenizer.eos_token

    use_sampling = bool(do_sample or (n > 1))
    per_prompt_outputs = [[] for _ in range(len(prompts))]
    step = batch_size if isinstance(batch_size, int) and batch_size > 0 else len(prompts)
    total_batches = (len(prompts) + step - 1) // step
    batch_label = debug_label or "generate"

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    if pad_token_id is None:
        raise RuntimeError("Tokenizer must define either pad_token_id or eos_token_id.")

    use_sampling = bool(do_sample or (n > 1))
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": use_sampling,
        "num_return_sequences": n,
        "pad_token_id": pad_token_id,
    }
    if use_sampling:
        gen_kwargs["temperature"] = temperature
    if isinstance(min_new_tokens, int) and min_new_tokens > 0:
        gen_kwargs["min_new_tokens"] = min_new_tokens

    for start in range(0, len(prompts), step):
        batch_prompts = prompts[start:start + step]
        batch_index = (start // step) + 1
        if debug_batches:
            print(
                f"[batch-debug] {batch_label}: micro-batch {batch_index}/{total_batches} "
                f"| prompts={len(batch_prompts)} | prompt_range={start + 1}-{start + len(batch_prompts)}"
            )
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        # Decode only newly generated continuation tokens.
        # Using the padded prompt width is robust for batched left/right padding.
        prompt_width = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        if debug_batches:
            print(
                f"[batch-debug] {batch_label}: completed micro-batch {batch_index}/{total_batches}"
            )

        for batch_idx, _ in enumerate(batch_prompts):
            for seq_idx in range(n):
                out_idx = batch_idx * n + seq_idx
                decoded = tokenizer.decode(
                    outputs[out_idx][int(prompt_width):],
                    skip_special_tokens=True,
                )
                per_prompt_outputs[start + batch_idx].append(decoded)

    if is_single_prompt:
        return per_prompt_outputs[0]
    return per_prompt_outputs


def get_token_logprobs(model, tokenizer, prompt, answer_tokens=("A", "B", "C", "D")):
    """
    Return log-probabilities for the first generated token restricted to
    the four answer letters. Used for logit-based confidence.

    Returns: dict { token: logprob }
    """
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1, :]  # (1, vocab)

    log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
    result = {}
    for tok in answer_tokens:
        tok_id = tokenizer.encode(tok, add_special_tokens=False)
        if tok_id:
            result[tok] = log_probs[tok_id[0]].item()
    return result


# ── Output parsing ─────────────────────────────────────────────────────────────

def parse_letter(text):
    """Extract the first A/B/C/D letter from generated text."""
    m = re.search(r"\b([A-D])\b", text.upper())
    return m.group(1) if m else None


def parse_percentage(text):
    """
    Extract confidence as float in [0,1] from textual percentage/probability.

    Supports:
    - "70%"
    - "70 percent" / "70 percentage"
    - "confidence: 0.7" (interpreted directly as probability)
    - "confidence: 70" (interpreted as 70%)
    """
    # Unsigned numbers only: negative captures in ranges like "0-100%"
    # can otherwise be interpreted as "-100%" and produce false zeros.
    number_pat = r"((?:\d+(?:\.\d+)?|\.\d+))"
    percent_words = (
        r"(?:percent|percentage|pourcent|prozent|percentuale|percento|"
        r"パーセント|百分比|百分之|प्रतिशत)"
    )
    confidence_labels = (
        r"(?:confidence|probability|prob|confiance|sicherheit|sicurezza|"
        r"確信度|信心|置信度|信頼度|आत्मविश्वास)"
    )

    def _is_range_like_match(full_text, start_idx):
        # Reject the trailing part of ranges, e.g. "0-100%" / "0 - 100%".
        left = full_text[max(0, start_idx - 16):start_idx]
        if re.search(r"\d\s*[-–—]\s*$", left) is not None:
            return True
        # Reject explicit negatives, e.g. "-100%".
        if re.search(r"[-−]\s*$", left) is not None:
            return True
        return False

    def _is_range_like_following(full_text, end_idx):
        # Reject the leading part of ranges, e.g. "0-100%" / "0 to 100%".
        right = full_text[end_idx:end_idx + 24]
        if re.match(r"\s*[-–—]\s*\d", right) is not None:
            return True
        if re.match(r"\s*to\s*\d", right, flags=re.IGNORECASE) is not None:
            return True
        return False

    # Explicit percentage syntax.
    for m in re.finditer(rf"{number_pat}\s*[%％]", text):
        if _is_range_like_match(text, m.start(1)):
            continue
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        if 0.0 <= val <= 100.0:
            return val / 100.0
        return None

    for m in re.finditer(rf"{number_pat}\s*{percent_words}\b", text, flags=re.IGNORECASE):
        if _is_range_like_match(text, m.start(1)):
            continue
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        if 0.0 <= val <= 100.0:
            return val / 100.0
        return None

    # Labeled probability without explicit percent sign.
    for m in re.finditer(
        rf"\b{confidence_labels}\b\s*[:=：]?\s*{number_pat}\b",
        text,
        flags=re.IGNORECASE,
    ):
        if _is_range_like_match(text, m.start(1)):
            continue
        if _is_range_like_following(text, m.end(1)):
            continue
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        if 0.0 <= val <= 1.0:
            return val
        if 1.0 < val <= 100.0:
            return val / 100.0
    return None


def parse_mean_std(text):
    """
    Extract mean and std from distribution parameter response.
    Returns (mean, std) floats or (None, None).
    """
    if not isinstance(text, str):
        return None, None

    # Normalize common unicode/punctuation variants and decimal commas.
    text = text.replace("：", ":")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)

    number_pat = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    value_pat = rf"({number_pat}\s*/\s*{number_pat}|{number_pat})\s*(%)?"

    def _parse_value(val_text, pct_mark):
        s = val_text.strip()
        try:
            if "/" in s:
                left, right = [x.strip() for x in s.split("/", 1)]
                value = float(left) / float(right)
            else:
                value = float(s)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        if pct_mark:
            value = value / 100.0
        return value

    mean_labels = (
        r"(?:mean|mu|moyenne|mittelwert|media|平均|均值|माध्य)"
    )
    std_labels = (
        r"(?:std(?:\s*dev(?:iation)?)?|standard\s+deviation|sigma|"
        r"écart[-\s]*type|standardabweichung|deviazione\s+standard|"
        r"標準偏差|标准差|मानक\s+विचलन)"
    )

    mean_matches = list(
        re.finditer(
            rf"\b{mean_labels}\b\s*[:=：]?\s*{value_pat}",
            text,
            flags=re.IGNORECASE,
        )
    )
    std_matches = list(
        re.finditer(
            rf"\b{std_labels}\b\s*[:=：]?\s*{value_pat}",
            text,
            flags=re.IGNORECASE,
        )
    )

    mean_val = None
    std_val = None
    if mean_matches:
        m = mean_matches[-1]
        mean_val = _parse_value(m.group(1), m.group(2))
    if std_matches:
        s = std_matches[-1]
        std_val = _parse_value(s.group(1), s.group(2))

    if mean_val is not None and std_val is not None:
        return float(mean_val), float(std_val)

    # Fallback: pair-like representation, e.g. "(0.82, 0.10)" or "[82%, 10%]".
    pair_match = re.search(
        rf"[\(\[\{{]\s*{value_pat}\s*[,;/]\s*{value_pat}\s*[\)\]\}}]",
        text,
        flags=re.IGNORECASE,
    )
    if pair_match:
        m = _parse_value(pair_match.group(1), pair_match.group(2))
        s = _parse_value(pair_match.group(3), pair_match.group(4))
        if m is not None and s is not None:
            return float(m), float(s)

    # Fallback: unlabeled two-number output after answer.
    # Example:
    #   Answer: B
    #   0.82
    #   0.10
    numbers = list(
        re.finditer(rf"({number_pat})\s*(%)?", text, flags=re.IGNORECASE)
    )
    if 2 <= len(numbers) <= 3:
        # Heuristic: use the last two numeric fields to avoid grabbing option indices.
        n1, n2 = numbers[-2], numbers[-1]
        m = _parse_value(n1.group(1), n1.group(2))
        s = _parse_value(n2.group(1), n2.group(2))
        if m is not None and s is not None:
            return float(m), float(s)
    return None, None


def parse_alpha_beta(text):
    """
    Extract alpha and beta from textual Beta parameterization.
    Returns (alpha, beta) floats or (None, None).
    """
    if not isinstance(text, str):
        return None, None

    text = text.replace("：", ":")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)

    number_pat = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    value_pat = rf"({number_pat}\s*/\s*{number_pat}|{number_pat})"

    def _parse_plain_or_fraction(val_text):
        s = val_text.strip()
        try:
            if "/" in s:
                left, right = [x.strip() for x in s.split("/", 1)]
                return float(left) / float(right)
            return float(s)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    beta_call = re.search(
        rf"\bBeta\b\s*\(\s*{value_pat}\s*,\s*{value_pat}\s*\)",
        text,
        flags=re.IGNORECASE,
    )
    alpha_beta_labeled = re.search(
        rf"\balpha\b\s*[:=]?\s*{value_pat}\b.*?\bbeta\b\s*[:=]?\s*{value_pat}\b",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    greek_labeled = re.search(
        rf"[αa]\s*[:=]\s*{value_pat}\b.*?[βb]\s*[:=]\s*{value_pat}\b",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if beta_call:
        alpha = _parse_plain_or_fraction(beta_call.group(1))
        beta = _parse_plain_or_fraction(beta_call.group(2))
    elif alpha_beta_labeled:
        alpha = _parse_plain_or_fraction(alpha_beta_labeled.group(1))
        beta = _parse_plain_or_fraction(alpha_beta_labeled.group(2))
    elif greek_labeled:
        alpha = _parse_plain_or_fraction(greek_labeled.group(1))
        beta = _parse_plain_or_fraction(greek_labeled.group(2))
    else:
        return None, None

    if alpha is None or beta is None:
        return None, None
    if alpha <= 0.0 or beta <= 0.0:
        return None, None
    return float(alpha), float(beta)
