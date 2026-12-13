"""Pure parsing helpers for external mathematical-reasoning benchmarks."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_GSM8K_GOLD = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_ANSWER = re.compile(
    r"(?:final\s+)?answer\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def normalise_number(raw: str) -> str | None:
    try:
        value = Decimal(raw.replace(",", "").strip())
    except InvalidOperation:
        return None
    return format(value.normalize(), "f")


def gsm8k_gold(answer: str) -> str:
    match = _GSM8K_GOLD.search(answer)
    if not match:
        raise ValueError("GSM8K answer has no #### final answer")
    value = normalise_number(match.group(1))
    if value is None:
        raise ValueError("invalid GSM8K final answer")
    return value


def predicted_answer(completion: str) -> str | None:
    """Return the last explicitly marked answer, avoiding arbitrary rationale numbers."""
    matches = list(_ANSWER.finditer(completion))
    return normalise_number(matches[-1].group(1)) if matches else None


def gsm8k_prompt(question: str) -> str:
    return (
        "Solve the following math word problem. Show your reasoning, then finish with "
        'a line of the form "Answer: <number>".\n\n'
        f"{question}"
    )
