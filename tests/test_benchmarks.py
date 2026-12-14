import pytest

from grpo_credit.benchmarks import gsm8k_gold, normalise_number, predicted_answer


def test_gsm8k_gold_and_number_normalisation():
    assert gsm8k_gold("work here\n#### 1,250") == "1250"
    assert normalise_number("12.50") == "12.5"


def test_prediction_requires_explicit_answer_and_last_one_wins():
    assert predicted_answer("There are 12 things.") is None
    assert predicted_answer("Answer: 10\nActually, final answer is 12.") == "12"
    assert predicted_answer("Final answer = $1,024") == "1024"


def test_boxed_answer_is_fallback_only():
    assert predicted_answer(r"so the total is \(\boxed{3}\).") == "3"
    assert predicted_answer(r"\boxed{1,024} then \boxed{\$18}") == "18"
    assert predicted_answer(r"\boxed{18 \text{ dollars}}") == "18"
    assert predicted_answer(r"\boxed{\frac{1}{2}}") is None
    assert predicted_answer(r"\boxed{5}" + "\nAnswer: 7") == "7"


def test_missing_gsm8k_gold_rejected():
    with pytest.raises(ValueError):
        gsm8k_gold("42")
