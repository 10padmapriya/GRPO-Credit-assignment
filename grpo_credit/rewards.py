"""Reward variants R0-R4 from the plan.

    R0 outcome-only     final answer only
    R1 correct prefix   steps before the first absolute failure
    R2 absolute step    every step that passes the absolute check
    R3 conditional step every step that passes the conditional check (error carried forward)
    R4 recovery bonus   R2 plus a bonus on each RECOVERY step

An unfinished solution (no readable Answer line) scores zero everywhere, step scores
included, so step rewards never pay for text that does not end.

Step variants are mixed with the outcome so every variant still optimises the answer:
    total = w * outcome + (1 - w) * mean(step scores)

``step_scores`` is what a per-token advantage implementation needs (one score per
step, applied to that step's tokens via ``Parsed.spans``); ``scalar_reward`` is the
sequence-level version that plugs straight into a stock GRPO trainer.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tasks import Problem
from .verifier import StepLabel, VerifyResult, verify

VARIANTS = ("R0", "R1", "R2", "R3", "R4")


@dataclass(frozen=True)
class RewardConfig:
    variant: str = "R0"
    outcome_weight: float = 0.5
    recovery_bonus: float = 0.5
    strict_parse: bool = False

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if not 0.0 <= self.outcome_weight <= 1.0:
            raise ValueError("outcome_weight must be in [0, 1]")


def step_scores(result: VerifyResult, cfg: RewardConfig) -> list[float]:
    n = result.n_steps
    if cfg.variant == "R0" or not result.finished:
        return [0.0] * n
    if cfg.variant == "R1":
        first = result.first_error
        cut = n if first is None else first - 1
        return [1.0 if k < cut else 0.0 for k in range(n)]
    if cfg.variant == "R2":
        return [float(a) for a in result.absolute]
    if cfg.variant == "R3":
        return [float(c) for c in result.conditional]
    # R4
    return [
        float(c.absolute) + (cfg.recovery_bonus if c.label is StepLabel.RECOVERY else 0.0)
        for c in result.checks
    ]


@dataclass
class RewardBreakdown:
    outcome: float
    steps: list[float]
    total: float


def reward(result: VerifyResult, cfg: RewardConfig) -> RewardBreakdown:
    outcome = float(result.answer_correct)
    steps = step_scores(result, cfg)
    if cfg.variant == "R0":
        total = outcome
    else:
        mean_step = sum(steps) / len(steps) if steps else 0.0
        total = cfg.outcome_weight * outcome + (1 - cfg.outcome_weight) * mean_step
    return RewardBreakdown(outcome=outcome, steps=steps, total=total)


def scalar_reward(problem: Problem, completion: str, cfg: RewardConfig) -> float:
    return reward(verify(problem, completion, strict=cfg.strict_parse), cfg).total


def _completion_text(c) -> str:
    """TRL passes plain strings, or chat messages [{"role": ..., "content": ...}]."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(m.get("content", "") for m in c if m.get("role", "assistant") == "assistant")
    if isinstance(c, dict):
        return c.get("content", "")
    return str(c)


def make_trl_reward_fn(cfg: RewardConfig):
    """Reward function for trl.GRPOTrainer. The dataset needs a ``problem_json``
    column (written by scripts/build_dataset.py); TRL forwards it as a kwarg."""
    from .tasks import Problem as _P

    def fn(prompts, completions, problem_json, **kwargs) -> list[float]:
        return [
            scalar_reward(_P.from_json(pj), _completion_text(c), cfg)
            for c, pj in zip(completions, problem_json)
        ]

    fn.__name__ = f"reward_{cfg.variant}"
    return fn
