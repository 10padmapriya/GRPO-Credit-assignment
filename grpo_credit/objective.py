"""Backend-agnostic pieces of the clipped GRPO objective.

The callables make the same formulas testable with Python scalars while training
passes ``torch.minimum`` and ``torch.exp`` for differentiable tensors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def clipped_surrogate(
    ratio: T,
    advantage: T,
    clip_eps: float,
    minimum: Callable[[T, T], T],
) -> T:
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps) if hasattr(ratio, "clamp") else min(
        max(ratio, 1 - clip_eps), 1 + clip_eps
    )
    return minimum(ratio * advantage, clipped_ratio * advantage)


def positive_reference_kl(
    logp: T,
    reference_logp: T,
    exponential: Callable[[T], T],
) -> T:
    """DeepSeekMath positive estimator: exp(r) - r - 1, r=log pref-log p."""
    delta = reference_logp - logp
    return exponential(delta) - delta - 1
