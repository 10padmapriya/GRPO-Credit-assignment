"""Parser and the two deterministic step verifiers.

For step k with model value v_k:

- absolute check:    v_k == true state s_k
- conditional check: v_k == op_k(v_{k-1}), using the model's OWN previous value
                     (v_0 = the start value from the prompt). Error carried forward.

The two checks give each step one of four labels. Because ops are deterministic,
the label follows from the pair (absolute, conditional):

    absolute  conditional  label        meaning
    pass      pass         CORRECT      on the true path and computed correctly
    fail      fail         NEW_ERROR    a fresh mistake (or a missing/unparseable step)
    fail      pass         PROPAGATED   right operation applied to an earlier wrong value
    pass      fail         RECOVERY     was off the true path, came back to it

(pass, pass) after an off-path step is possible when an op merges values (e.g. mod);
it is labelled CORRECT and flagged ``rejoined``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from .tasks import Problem

_STEP_LINE = re.compile(r"^[ \t>*#-]*step\s*(\d+)\s*[:.)=-]\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_ANSWER_LINE = re.compile(r"^[ \t>*#-]*(?:final\s+)?answer\s*[:=]\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_INT = re.compile(r"-?\d[\d,]*")
# strict: a bare number, or "<int> <op> <int> = <int>"; the value is the last number
_STRICT = re.compile(
    r"^\**\s*(?:-?\d[\d,]*\s*(?:[-+*x\u00d7]|mod)\s*-?\d[\d,]*\s*=\s*)?(-?\d[\d,]*)\s*\**\.?\s*$",
    re.IGNORECASE)


class StepLabel(str, Enum):
    CORRECT = "correct"
    NEW_ERROR = "new_error"
    PROPAGATED = "propagated"
    RECOVERY = "recovery"


def _to_int(s: str) -> int | None:
    try:
        return int(s.replace(",", ""))
    except ValueError:
        return None


def _value(rest: str, strict: bool) -> int | None:
    """Strict: the line must be a number or "<a> <op> <b> = <result>". Lenient: the
    last integer on the line (so "Step 2: 21 + 12 = 33" parses as 33)."""
    rest = rest.strip()
    if strict:
        m = _STRICT.match(rest)
        return _to_int(m.group(1)) if m else None
    nums = _INT.findall(rest)
    return _to_int(nums[-1]) if nums else None


@dataclass
class Parsed:
    steps: list[int | None]                 # one slot per step; None = missing or unparseable
    spans: list[tuple[int, int] | None]     # character span of each step's line in the completion
    answer: int | None
    answer_span: tuple[int, int] | None
    n_extra: int = 0                        # Step lines numbered past the last step (kept writing)

    @property
    def n_missing(self) -> int:
        return sum(v is None for v in self.steps)


def parse_completion(text: str, n_steps: int, strict: bool = False) -> Parsed:
    """Read "Step k: <value>" lines and the final "Answer: <value>" line.

    The first line for each step index wins (a model that rewrites step 3 later does
    not get to overwrite it). The last Answer line wins.
    """
    steps: list[int | None] = [None] * n_steps
    spans: list[tuple[int, int] | None] = [None] * n_steps
    n_extra = 0
    for m in _STEP_LINE.finditer(text):
        k = int(m.group(1))
        n_extra += k > n_steps
        if 1 <= k <= n_steps and spans[k - 1] is None:
            spans[k - 1] = (m.start(), m.end())
            steps[k - 1] = _value(m.group(2), strict)
    answer, answer_span = None, None
    for m in _ANSWER_LINE.finditer(text):
        answer, answer_span = _value(m.group(1), strict), (m.start(), m.end())
    return Parsed(steps=steps, spans=spans, answer=answer, answer_span=answer_span, n_extra=n_extra)


def parse_blocks(text: str, n_steps: int) -> Parsed:
    """Lenient reader for free-form solutions, used only to build warm-up data and for
    diagnostics (rewards use ``parse_completion``).

    A step's block runs from its first "Step k" heading to the next heading for a
    different step (or the Answer line); its value is the last integer in the block.
    So "### Step 3: Add 6\\n\\\\[ 9 + 6 = 15 \\\\]" reads as 15, not 6. A heading
    with nothing computed under it ("Step 3: Add 6") still reads as the operand.
    """
    heads = [(int(m.group(1)), m.start()) for m in _STEP_LINE.finditer(text)]
    ans = list(_ANSWER_LINE.finditer(text))
    end_all = ans[-1].start() if ans else len(text)
    steps: list[int | None] = [None] * n_steps
    spans: list[tuple[int, int] | None] = [None] * n_steps
    for i, (k, s) in enumerate(heads):
        if not 1 <= k <= n_steps or spans[k - 1] is not None or s >= end_all:
            continue
        e = next((s2 for k2, s2 in heads[i + 1:] if k2 != k), end_all)
        e = min(e, end_all)
        body = text[s:e]
        body = body[body.lower().index("step") + 4:]
        body = re.sub(r"^\s*\d+", "", body)  # drop the step number itself
        nums = _INT.findall(body)
        spans[k - 1] = (s, e)
        steps[k - 1] = _to_int(nums[-1]) if nums else None
    answer, answer_span = None, None
    if ans:
        m = ans[-1]
        nums = _INT.findall(m.group(1)) or _INT.findall(text[m.end():m.end() + 80])[:1]
        answer = _to_int(nums[-1]) if nums else None
        answer_span = (m.start(), m.end())
    return Parsed(steps=steps, spans=spans, answer=answer, answer_span=answer_span)


def render_strict(values: list[int | None], answer: int | None) -> str | None:
    """Bare-number format ("Step k: <number>"), or None if anything is missing. Kept for
    tests and comparison; warm-up data uses ``tasks.render_worked``."""
    if answer is None or any(v is None for v in values):
        return None
    lines = [f"Step {k}: {v}" for k, v in enumerate(values, 1)]
    lines.append(f"Answer: {answer}")
    return "\n".join(lines)


@dataclass
class StepCheck:
    k: int                     # 1-based step index
    value: int | None          # what the model wrote
    true: int                  # ground-truth state
    expected_given_prev: int | None  # op_k applied to the model's previous value
    absolute: bool
    conditional: bool
    prev_on_path: bool
    hard: bool                 # is this a hard-op step
    label: StepLabel

    @property
    def rejoined(self) -> bool:
        return self.label is StepLabel.CORRECT and not self.prev_on_path


def check_steps(problem: Problem, values: list[int | None]) -> list[StepCheck]:
    if len(values) != problem.n_steps:
        raise ValueError(f"expected {problem.n_steps} values, got {len(values)}")
    checks = []
    prev_val: int | None = problem.start
    prev_on_path = True
    for k, op in enumerate(problem.ops, 1):
        v, true = values[k - 1], problem.states[k]
        expected = op.apply(prev_val) if prev_val is not None else None
        absolute = v is not None and v == true
        conditional = v is not None and expected is not None and v == expected
        if absolute and conditional:
            label = StepLabel.CORRECT
        elif absolute:
            label = StepLabel.RECOVERY
        elif conditional:
            label = StepLabel.PROPAGATED
        else:
            label = StepLabel.NEW_ERROR
        checks.append(StepCheck(k, v, true, expected, absolute, conditional, prev_on_path, op.hard, label))
        prev_val, prev_on_path = v, absolute
    return checks


@dataclass
class VerifyResult:
    problem_id: str
    parsed: Parsed
    checks: list[StepCheck]
    answer_correct: bool
    label_counts: dict[str, int] = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.checks)

    @property
    def finished(self) -> bool:
        """The solution ends with a readable Answer line."""
        return self.parsed.answer is not None

    @property
    def absolute(self) -> list[bool]:
        return [c.absolute for c in self.checks]

    @property
    def conditional(self) -> list[bool]:
        return [c.conditional for c in self.checks]

    @property
    def labels(self) -> list[StepLabel]:
        return [c.label for c in self.checks]

    @property
    def first_error(self) -> int | None:
        """1-based index of the first step that fails the absolute check."""
        return next((c.k for c in self.checks if not c.absolute), None)

    @property
    def all_steps_correct(self) -> bool:
        return all(self.absolute)

    @property
    def right_answer_wrong_step(self) -> bool:
        """Correct final answer reached through at least one wrong step (errors cancelled,
        a lucky guess, or a skipped step). Invisible to outcome-only reward."""
        return self.answer_correct and not self.all_steps_correct

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id,
            "steps": self.parsed.steps,
            "answer": self.parsed.answer,
            "answer_correct": self.answer_correct,
            "finished": self.finished,
            "n_extra": self.parsed.n_extra,
            "absolute": self.absolute,
            "conditional": self.conditional,
            "labels": [lab.value for lab in self.labels],
            "first_error": self.first_error,
            "right_answer_wrong_step": self.right_answer_wrong_step,
        }


def verify(problem: Problem, completion: str, strict: bool = False) -> VerifyResult:
    parsed = parse_completion(completion, problem.n_steps, strict=strict)
    checks = check_steps(problem, parsed.steps)
    counts = Counter(c.label.value for c in checks)
    return VerifyResult(
        problem_id=problem.id,
        parsed=parsed,
        checks=checks,
        answer_correct=parsed.answer is not None and parsed.answer == problem.answer,
        label_counts={lab.value: counts.get(lab.value, 0) for lab in StepLabel},
    )
