import math

import pytest

from grpo_credit.objective import clipped_surrogate, positive_reference_kl


def test_clipped_surrogate_handles_advantage_sign():
    assert clipped_surrogate(2.0, 1.0, 0.2, min) == pytest.approx(1.2)
    assert clipped_surrogate(2.0, -1.0, 0.2, min) == pytest.approx(-2.0)
    assert clipped_surrogate(0.5, -1.0, 0.2, min) == pytest.approx(-0.8)
    assert clipped_surrogate(1.0, 3.0, 0.2, min) == pytest.approx(3.0)


def test_positive_reference_kl_is_zero_at_reference_and_positive_elsewhere():
    assert positive_reference_kl(-2.0, -2.0, math.exp) == 0.0
    assert positive_reference_kl(-2.0, -1.5, math.exp) > 0
    assert positive_reference_kl(-1.5, -2.0, math.exp) > 0
