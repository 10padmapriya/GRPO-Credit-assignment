"""Pure parsing helpers for external mathematical-reasoning benchmarks."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_GSM8K_GOLD = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_ANSWER = re.compile(
    r"(?:final\s+)?answer\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
# \boxed{42}, \boxed{1,024}, \boxed{\$18}, \boxed{18 \text{ dollars}}; not \boxed{\frac{1}{2}}
_BOXED = re.compile(r"\\boxed\{\s*(?:\\?\$\s*)?(-?[\d,]*\.?\d+)\s*(?:\\text\{[^}]*\}\s*)?\}")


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
    """Return the last explicitly marked answer, avoiding arbitrary rationale numbers.

    An "Answer:" line wins. Otherwise fall back to the last LaTeX ``\\boxed{...}``
    whose content is a plain number: Qwen2.5-Instruct usually ends GSM8K solutions
    with ``\\boxed{n}`` even when asked for an Answer line.
    """
    matches = list(_ANSWER.finditer(completion))
    if matches:
        return normalise_number(matches[-1].group(1))
    boxed = list(_BOXED.finditer(completion))
    return normalise_number(boxed[-1].group(1)) if boxed else None


def gsm8k_prompt(question: str) -> str:
    return (
        "Solve the following math word problem. Show your reasoning, then finish with "
        'a line of the form "Answer: <number>".\n\n'
        f"{question}"
    )
