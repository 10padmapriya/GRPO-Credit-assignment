"""Data for the format warm-up (a short SFT run before GRPO).

Two sources:

- "self" (default): the base model's OWN solutions, read with the lenient block
  parser and rewritten in the worked format ("Step k: 8 * 3 = 24") with the model's
  values kept, right or wrong. This teaches the format without teaching arithmetic, so base
  accuracy (and the low-success settings E2 needs) stays roughly where it was.
- "reference": the generator's correct solutions. Simpler, but it also teaches
  arithmetic and raises base accuracy.

The warm-up mix never uses the held-out chain length (6 steps).
"""

from __future__ import annotations

import random

from .tasks import Problem, TaskConfig, generate_problem, render_worked
from .verifier import parse_blocks, verify

WARMUP_STEPS = (2, 3, 4, 8)          # 6 is the held-out length
WARMUP_OPERANDS = (5, 10, 20)
# long chains: without them the model never learns to stop after step 12 or 16 and keeps
# writing steps until it is truncated
LONG_STEPS = (12, 16)
LONG_OPERANDS = (20, 50, 100)
HARD_SHARE = 0.3


def warmup_problems(n: int, seed: int = 50_000, steps=WARMUP_STEPS, operands=WARMUP_OPERANDS,
                    prefix: str = "warmup") -> list[Problem]:
    """A mixed bag of settings so the format is learned across lengths and step types."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        n_steps = rng.choice(steps)
        hard = n_steps >= 2 and rng.random() < HARD_SHARE
        cfg = TaskConfig(
            n_steps=n_steps,
            hard_op="mod" if hard else None,
            hard_pos=rng.choice(["early", "late"]) if hard else "late",
            max_operand=rng.choice(operands),
        )
        out.append(generate_problem(cfg, rng, f"{prefix}-{i}"))
    return out


def self_example(problem: Problem, completion: str) -> dict | None:
    """Worked-format rewrite of the model's own solution, or None if a step or the
    answer could not be read at all."""
    parsed = parse_blocks(completion, problem.n_steps)
    return self_example_from_values(problem, parsed.steps, parsed.answer)


def self_example_from_values(problem: Problem, steps, answer) -> dict | None:
    text = render_worked(problem, steps, answer)
    if text is None:
        return None
    r = verify(problem, text)
    return {
        "id": problem.id,
        "prompt": problem.prompt(),
        "completion": text,
        "source": "self",
        "answer_correct": r.answer_correct,
        "step_acc": sum(r.absolute) / problem.n_steps,
        "steps": list(steps),
        "answer": answer,
    }


def reference_example(problem: Problem) -> dict:
    return {
        "id": problem.id,
        "prompt": problem.prompt(),
        "completion": problem.reference_solution(),
        "source": "reference",
        "answer_correct": True,
        "step_acc": 1.0,
    }
