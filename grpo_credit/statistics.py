"""Dependency-free uncertainty estimates for paired evaluation predictions."""

from __future__ import annotations

import math
import random


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of no values")
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def bootstrap_mean_ci(
    values: list[float | bool],
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return mean and percentile bootstrap interval over evaluation examples."""
    xs = [float(x) for x in values]
    if not xs:
        raise ValueError("need at least one value")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = random.Random(seed)
    n = len(xs)
    draws = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    alpha = (1 - confidence) / 2
    return sum(xs) / n, _percentile(draws, alpha), _percentile(draws, 1 - alpha)


def paired_bootstrap_difference(
    left: list[float | bool],
    right: list[float | bool],
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired interval for mean(left - right), preserving problem identity."""
    if len(left) != len(right) or not left:
        raise ValueError("paired samples must have the same non-zero length")
    diffs = [float(a) - float(b) for a, b in zip(left, right)]
    return bootstrap_mean_ci(diffs, confidence, n_resamples, seed)


def mcnemar_exact(left: list[bool], right: list[bool]) -> dict[str, int | float]:
    """Exact two-sided McNemar test for paired binary outcomes."""
    if len(left) != len(right) or not left:
        raise ValueError("paired samples must have the same non-zero length")
    left_only = sum(a and not b for a, b in zip(left, right))
    right_only = sum(b and not a for a, b in zip(left, right))
    discordant = left_only + right_only
    if discordant == 0:
        p = 1.0
    else:
        k = min(left_only, right_only)
        lower_tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2 ** discordant)
        p = min(1.0, 2 * lower_tail)
    return {
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "discordant": discordant,
        "p_value": p,
    }
