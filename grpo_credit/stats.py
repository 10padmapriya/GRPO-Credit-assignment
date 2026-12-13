"""Summary statistics for sampled solutions, grouped the way GRPO sees them.

Input: for each problem, the G verified samples drawn for it (one GRPO group).
The key number for "signal starvation" is the informative-group rate: the share of
groups whose rewards are not all equal. GRPO normalises rewards within a group, so a
group where every sample gets the same reward contributes zero gradient.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .rewards import RewardConfig, reward
from .tasks import Problem
from .verifier import StepLabel, VerifyResult


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _format_ok(r: VerifyResult) -> bool:
    return r.parsed.n_missing == 0 and r.parsed.answer is not None


def informative(rewards: list[float], tol: float = 1e-9) -> bool:
    return len(rewards) > 1 and max(rewards) - min(rewards) > tol


@dataclass
class GroupStats:
    n_problems: int
    samples_per_problem: int
    answer_acc: float                 # mean over all samples = expected outcome reward
    pass_at_g: float                  # share of problems with >= 1 correct sample
    all_steps_correct: float
    all_equations_correct: float        # complete equation correct at every step
    full_equation_acc: float            # complete equation accuracy over step slots
    equation_parse_rate: float
    equation_arithmetic_acc: float | None  # conditional on a parsed equation
    equation_operation_acc: float | None   # requested operator/operand, conditional on parse
    equation_chain_acc: float | None       # lhs follows reported chain, conditional on parse
    step_acc_by_pos: list[float]      # absolute-check accuracy at step 1..n
    hard_step_acc: float | None       # absolute accuracy on hard-op steps (None if no hard op)
    easy_step_acc: float
    label_shares: dict[str, float]
    parse_fail_rate: float            # share of step slots missing or unparseable
    no_answer_rate: float
    extra_step_rate: float            # share of samples with a Step line past the last step
    identical_groups: float           # share of groups whose samples all give the same values
    format_ok: float                  # share of samples with every step line and an Answer line
    acc_given_format_ok: float        # answer accuracy among well-formatted samples (arithmetic alone)
    right_answer_wrong_step: float    # share of CORRECT answers with a wrong step
    verified_correction_rate: float | None  # RECOVERY given a parsed off-path predecessor
    off_path_new_error_rate: float | None   # neither propagation nor recovery after an error
    informative_groups: dict[str, float]  # per reward variant

    def row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("step_acc_by_pos", "label_shares", "informative_groups")}
        d.update({f"step{k}_acc": v for k, v in enumerate(self.step_acc_by_pos, 1)})
        d.update({f"label_{k}": v for k, v in self.label_shares.items()})
        d.update({f"informative_{k}": v for k, v in self.informative_groups.items()})
        return d


def summarize(
    problems: list[Problem],
    groups: list[list[VerifyResult]],
    variants: tuple[str, ...] = ("R0", "R1", "R2", "R3"),
) -> GroupStats:
    if len(problems) != len(groups) or not groups:
        raise ValueError("need one non-empty group of results per problem")
    n_steps = problems[0].n_steps
    if any(p.n_steps != n_steps for p in problems):
        raise ValueError("summarize one chain length at a time")
    flat = [r for g in groups for r in g]

    labels = Counter(lab.value for r in flat for lab in r.labels)
    total_slots = sum(labels.values())
    hard, easy = [], []
    for p, g in zip(problems, groups):
        for r in g:
            for c in r.checks:
                (hard if c.hard else easy).append(c.absolute)
    correct = [r for r in flat if r.answer_correct]
    parsed_equations = [c for r in flat for c in r.checks if c.equation_parsed]
    correction_slots = [
        c for r in flat for c in r.checks
        if not c.prev_on_path and c.expected_given_prev is not None
    ]

    inf = {}
    for v in variants:
        cfg = RewardConfig(v)
        inf[v] = _mean(informative([reward(r, cfg).total for r in g]) for g in groups)

    return GroupStats(
        n_problems=len(problems),
        samples_per_problem=_mean(len(g) for g in groups),
        answer_acc=_mean(r.answer_correct for r in flat),
        pass_at_g=_mean(any(r.answer_correct for r in g) for g in groups),
        all_steps_correct=_mean(r.all_steps_correct for r in flat),
        all_equations_correct=_mean(all(c.equation_correct for c in r.checks) for r in flat),
        full_equation_acc=_mean(c.equation_correct for r in flat for c in r.checks),
        equation_parse_rate=_mean(c.equation_parsed for r in flat for c in r.checks),
        equation_arithmetic_acc=(
            _mean(c.equation_arithmetic for c in parsed_equations) if parsed_equations else None
        ),
        equation_operation_acc=(
            _mean(c.equation_operation for c in parsed_equations) if parsed_equations else None
        ),
        equation_chain_acc=(
            _mean(c.equation_chain for c in parsed_equations) if parsed_equations else None
        ),
        step_acc_by_pos=[_mean(r.checks[k].absolute for r in flat) for k in range(n_steps)],
        hard_step_acc=_mean(hard) if hard else None,
        easy_step_acc=_mean(easy),
        label_shares={lab.value: labels.get(lab.value, 0) / total_slots for lab in StepLabel},
        parse_fail_rate=_mean(v is None for r in flat for v in r.parsed.steps),
        no_answer_rate=_mean(r.parsed.answer is None for r in flat),
        extra_step_rate=_mean(r.parsed.n_extra > 0 for r in flat),
        identical_groups=_mean(len({(tuple(r.parsed.steps), r.parsed.answer) for r in g}) == 1 for g in groups),
        format_ok=_mean(_format_ok(r) for r in flat),
        acc_given_format_ok=_mean(r.answer_correct for r in flat if _format_ok(r)) if any(_format_ok(r) for r in flat) else 0.0,
        right_answer_wrong_step=_mean(r.right_answer_wrong_step for r in correct) if correct else 0.0,
        verified_correction_rate=(
            _mean(c.label is StepLabel.RECOVERY for c in correction_slots)
            if correction_slots else None
        ),
        off_path_new_error_rate=(
            _mean(c.label is StepLabel.NEW_ERROR for c in correction_slots)
            if correction_slots else None
        ),
        informative_groups=inf,
    )


def pick_operands(acc_by_operand: dict[int, float], targets=(0.10, 0.50)) -> dict[float, int]:
    """For each target success rate, the operand size whose measured accuracy is closest."""
    if not acc_by_operand:
        return {}
    return {t: min(acc_by_operand, key=lambda m: abs(acc_by_operand[m] - t)) for t in targets}
