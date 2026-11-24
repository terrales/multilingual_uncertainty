"""
mappers/mask_answer.py

Utilities to mask answer-bearing artifacts in uncertainty expressions.
This helps prevent leakage from answer letters/content into confidence mapping.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional


LETTER_PATTERN = re.compile(r"\b([Aa]|[Bb]|[Cc]|[Dd])\b")


def mask_answer_letter(text: str, token: str = "[ANSWER_LETTER]") -> str:
    """
    Replace standalone A/B/C/D letters with a placeholder token.
    """
    return LETTER_PATTERN.sub(token, text)


def mask_choice_content(
    text: str,
    choices: Iterable[str],
    *,
    replacement_prefix: str = "[OPTION_",
) -> str:
    """
    Replace exact choice strings if they appear in the expression text.
    """
    masked = text
    for idx, choice in enumerate(choices):
        c = (choice or "").strip()
        if not c:
            continue
        token = f"{replacement_prefix}{idx}]"
        masked = re.sub(re.escape(c), token, masked, flags=re.IGNORECASE)
    return masked


def mask_expression(
    text: str,
    *,
    mask_letters: bool = True,
    mask_choices: bool = False,
    choices: Optional[Iterable[str]] = None,
) -> str:
    """
    End-to-end masker for one uncertainty expression.
    """
    masked = text or ""
    if mask_letters:
        masked = mask_answer_letter(masked)
    if mask_choices and choices is not None:
        masked = mask_choice_content(masked, choices)
    return " ".join(masked.split())


def row_choices(row: Dict[str, str]) -> List[str]:
    """
    Read options from CSV/JSON rows that use Option_A..Option_D.
    """
    return [
        row.get("Option_A", ""),
        row.get("Option_B", ""),
        row.get("Option_C", ""),
        row.get("Option_D", ""),
    ]
