"""Error injection for the recovery experiments (E4 evaluation, E5 training).

Prefill a solution with the true values up to step k-1 and a wrong value at step k,
let the model continue, then label every later step. Recovery = the model gets back
to the true state at some step after k.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .tasks import Problem
from .verifier import StepLabel, VerifyResult, verify


def wrong_value(true: int, rng: random.Random, max_delta: int | None = None) -> int:
    """A plausible wrong value near the true one (never equal, never negative)."""
    max_delta = max_delta or max(3, abs(true) // 5)
    while True:
        v = true + rng.choice([-1, 1]) * rng.randint(1, max_delta)
        if v != true and v >= 0:
            return v


def injected_prefix(problem: Problem, k: int, wrong: int) -> str:
    """Solution text with true steps 1..k-1 and ``wrong`` at step k, ending in a newline
    so the model continues at step k+1."""
    if not 1 <= k <= problem.n_steps:
        raise ValueError(f"k must be in 1..{problem.n_steps}")
    if wrong == problem.states[k]:
        raise ValueError("injected value equals the true state")
    lines = [f"Step {j}: {problem.ops[j - 1].equation(problem.states[j - 1])}" for j in range(1, k)]
    # the injected step reads as an arithmetic slip: "Step k: 8 * 3 = 26"
    lines.append(f"Step {k}: {problem.ops[k - 1].equation(problem.states[k - 1], wrong)}")
    return "\n".join(lines) + "\n"


def injection_point(problem: Problem, where: str) -> int:
    """'early' = step 1, 'middle' = halfway, 'late' = second to last (so at least one
    step is left to recover on)."""
    n = problem.n_steps
    if n < 2:
        raise ValueError("need at least 2 steps to test recovery")
    return {"early": 1, "middle": max(1, n // 2), "late": n - 1}[where]


@dataclass
class InjectionCase:
    problem: Problem
    k: int
    wrong: int
    prefix: str


def make_injection_cases(
    problems: list[Problem], where: str, seed: int = 0
) -> list[InjectionCase]:
    rng = random.Random(seed)
    cases = []
    for p in problems:
        k = injection_point(p, where)
        w = wrong_value(p.states[k], rng)
        cases.append(InjectionCase(p, k, w, injected_prefix(p, k, w)))
    return cases


@dataclass
class RecoveryOutcome:
    k: int
    recovered: bool                # true state reached again at some step after k
    recovery_step: int | None      # first such step
    stayed_consistent: bool        # every later step PROPAGATED (followed its own mistake)
    answer_correct: bool
    labels_after: list[str]
    recovery_kind: str | None      # fixed, lucky, or None
    genuine_correction: bool       # fixed and complete equation matches the true operation
    false_correction: bool         # fixed with a parsed but invalid/miscopied equation
    unverified_correction: bool    # fixed but no complete equation was parseable


def score_continuation(case: InjectionCase, continuation: str) -> tuple[VerifyResult, RecoveryOutcome]:
    result = verify(case.problem, case.prefix + continuation)
    after = result.checks[case.k:]  # steps k+1..n
    rec = next((c.k for c in after if c.absolute), None)
    recovery_check = result.checks[rec - 1] if rec is not None else None
    kind = None
    if recovery_check is not None:
        kind = "fixed" if recovery_check.label is StepLabel.RECOVERY else "lucky"
    parsed_equation = result.parsed.equations[rec - 1] if rec is not None else None
    outcome = RecoveryOutcome(
        k=case.k,
        recovered=rec is not None,
        recovery_step=rec,
        stayed_consistent=bool(after) and all(c.label is StepLabel.PROPAGATED for c in after),
        answer_correct=result.answer_correct,
        labels_after=[c.label.value for c in after],
        recovery_kind=kind,
        genuine_correction=bool(kind == "fixed" and recovery_check.equation_correct),
        false_correction=bool(
            kind == "fixed" and parsed_equation is not None and not recovery_check.equation_correct
        ),
        unverified_correction=bool(kind == "fixed" and parsed_equation is None),
    )
    return result, outcome
