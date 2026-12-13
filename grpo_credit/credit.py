"""GRPO advantages with optional step-level credit (no torch here, so it is unit-tested).

For one group of G answers to the same problem:

    outcome advantage  a_i     = normalise(outcome_i over the group)
    step-k advantage   a_i,k   = normalise(step-k score_i over the group)

    credit for a token in step k of answer i = w * a_i + (1 - w) * a_i,k
    credit for a token outside any step line = w * a_i
    R0: every token gets a_i (full weight)

normalise(x) = (x - mean) / (std + eps); a group where every value ties gives 0.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rewards import RewardConfig, reward
from .verifier import VerifyResult

EPS = 1e-6


def group_normalise(xs: list[float], eps: float = EPS) -> list[float]:
    if not xs:
        return []
    if max(xs) - min(xs) < 1e-9:
        return [0.0] * len(xs)
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
    return [(x - m) / (sd + eps) for x in xs]


@dataclass
class Credit:
    outside: float          # credit for tokens outside every step line
    per_step: list[float]   # credit for tokens on step k's line (k = 1..n)
    total_reward: float     # the scalar reward, for logging


def group_credit(
    results: list[VerifyResult],
    cfg: RewardConfig,
    assignment: str = "local",
) -> list[Credit]:
    """Build group-relative credit.

    ``local`` normalises every step position separately and assigns that advantage
    only to tokens on the corresponding line. ``scalar`` normalises the configured
    total reward once and broadcasts it to every completion token. The latter is
    the required control for separating reward information from credit locality.
    """
    if assignment not in {"local", "scalar"}:
        raise ValueError(f"unknown credit assignment {assignment!r}")
    rewards = [reward(r, cfg) for r in results]
    if assignment == "scalar":
        advantages = group_normalise([rb.total for rb in rewards])
        return [
            Credit(a, [a] * r.n_steps, rb.total)
            for a, r, rb in zip(advantages, results, rewards)
        ]
    a_out = group_normalise([rb.outcome for rb in rewards])
    if cfg.variant == "R0":
        return [Credit(a, [a] * r.n_steps, rb.total) for a, r, rb in zip(a_out, results, rewards)]
    w = cfg.outcome_weight
    n = results[0].n_steps
    a_steps = [group_normalise([rb.steps[k] for rb in rewards]) for k in range(n)]  # [k][i]
    out = []
    for i, rb in enumerate(rewards):
        base = w * a_out[i]
        out.append(Credit(base, [base + (1 - w) * a_steps[k][i] for k in range(n)], rb.total))
    return out


def token_char_spans(pieces: list[str]) -> list[tuple[int, int]]:
    """Character span of each token, from the decoded text of each token on its own."""
    spans, pos = [], 0
    for p in pieces:
        spans.append((pos, pos + len(p)))
        pos += len(p)
    return spans


def token_credit(credit: Credit, step_spans: list[tuple[int, int] | None],
                 tok_spans: list[tuple[int, int]]) -> list[float]:
    """Credit per token. A token belongs to step k if it starts inside step k's line."""
    out = []
    for s, _ in tok_spans:
        c = credit.outside
        for k, sp in enumerate(step_spans):
            if sp is not None and sp[0] <= s < sp[1]:
                c = credit.per_step[k]
                break
        out.append(c)
    return out
