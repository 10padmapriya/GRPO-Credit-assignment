"""Hand-built cases for the parser, the two checks and all four step labels.

Running example from the plan: true path 3 -> 7 -> 14 (add 4, multiply by 2).
"""

import pytest

from grpo_credit import Op, Problem, StepLabel, check_steps, parse_completion, verify

L = StepLabel


def make(start, ops):
    states = [start]
    for op in ops:
        states.append(op.apply(states[-1]))
    return Problem(id="t", start=start, ops=ops, states=states)


@pytest.fixture
def p():
    return make(3, [Op("add", 4), Op("mul", 2)])  # 3 -> 7 -> 14


# ---- the four labels -------------------------------------------------------

def test_correct(p):
    r = verify(p, "Step 1: 7\nStep 2: 14\nAnswer: 14")
    assert r.labels == [L.CORRECT, L.CORRECT]
    assert r.answer_correct and r.all_steps_correct and not r.right_answer_wrong_step


def test_new_error(p):
    r = verify(p, "Step 1: 7\nStep 2: 15\nAnswer: 15")
    assert r.labels == [L.CORRECT, L.NEW_ERROR]
    assert r.first_error == 2 and not r.answer_correct


def test_propagated(p):
    r = verify(p, "Step 1: 8\nStep 2: 16\nAnswer: 16")
    assert r.labels == [L.NEW_ERROR, L.PROPAGATED]
    assert r.absolute == [False, False]
    assert r.conditional == [False, True]
    assert r.checks[1].expected_given_prev == 16


def test_recovery(p):
    r = verify(p, "Step 1: 8\nStep 2: 14\nAnswer: 14")
    assert r.labels == [L.NEW_ERROR, L.RECOVERY]
    assert r.answer_correct and r.right_answer_wrong_step


def test_rejoined_through_mod_is_correct_and_flagged():
    q = make(10, [Op("add", 3), Op("mod", 5)])  # 10 -> 13 -> 3
    r = verify(q, "Step 1: 18\nStep 2: 3\nAnswer: 3")  # 18 % 5 == 3: wrong step, valid op
    assert r.labels == [L.NEW_ERROR, L.CORRECT]
    assert r.checks[1].rejoined and r.checks[1].hard
    assert r.right_answer_wrong_step  # outcome-only reward cannot see this


def test_new_error_after_error(p):
    r = verify(p, "Step 1: 8\nStep 2: 20\nAnswer: 20")
    assert r.labels == [L.NEW_ERROR, L.NEW_ERROR]


# ---- missing and unparseable steps ------------------------------------------

def test_missing_step_is_new_error_and_breaks_conditional(p):
    r = verify(p, "Step 2: 14\nAnswer: 14")
    assert r.labels == [L.NEW_ERROR, L.RECOVERY]  # nothing to carry forward from
    assert r.checks[1].expected_given_prev is None


def test_unparseable_step(p):
    r = verify(p, "Step 1: seven\nStep 2: 14\nAnswer: 14")
    assert r.parsed.steps == [None, 14]
    assert r.labels[0] is L.NEW_ERROR


def test_no_answer_line_means_outcome_wrong(p):
    r = verify(p, "Step 1: 7\nStep 2: 14")
    assert r.all_steps_correct and not r.answer_correct


# ---- parser details -----------------------------------------------------------

def test_lenient_takes_last_integer_on_line():
    parsed = parse_completion("Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 14\nAnswer: 14", 2)
    assert parsed.steps == [7, 14] and parsed.answer == 14


def test_full_equation_must_match_lhs_operator_operand_and_result(p):
    good = verify(p, "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 14\nAnswer: 14")
    assert good.equation_correct == [True, True]
    assert good.equation_arithmetic == [True, True]
    assert good.equation_operation == [True, True]
    assert good.equation_chain == [True, True]

    # The final values alone are right, but the written working is not.
    bad = verify(p, "Step 1: 99 + 4 = 7\nStep 2: 7 + 2 = 14\nAnswer: 14")
    assert bad.absolute == [True, True]
    assert bad.equation_correct == [False, False]
    assert bad.equation_arithmetic == [False, False]
    assert bad.equation_operation == [True, False]
    assert bad.equation_chain == [False, True]


def test_bare_values_are_not_full_equations(p):
    result = verify(p, "Step 1: 7\nStep 2: 14\nAnswer: 14")
    assert result.all_steps_correct
    assert result.equation_parsed == [False, False]
    assert result.equation_correct == [False, False]


def test_strict_rejects_trailing_prose():
    parsed = parse_completion("Step 1: 3 + 4 = 7, done\nStep 2: 14\nAnswer: 14", 2, strict=True)
    assert parsed.steps == [None, 14]


def test_commas_case_and_markdown():
    parsed = parse_completion("**step 1:** 1,234\n- STEP 2 = 2,468\nFinal answer: 2,468", 2)
    assert parsed.steps == [1234, 2468] and parsed.answer == 2468


def test_first_step_line_wins_last_answer_wins():
    parsed = parse_completion("Step 1: 7\nStep 1: 9\nAnswer: 1\nAnswer: 2", 1)
    assert parsed.steps == [7] and parsed.answer == 2


def test_out_of_range_steps_ignored():
    parsed = parse_completion("Step 0: 5\nStep 1: 7\nStep 9: 1", 1)
    assert parsed.steps == [7]


def test_spans_point_at_step_lines(p):
    text = "Let me think.\nStep 1: 7\nStep 2: 14\nAnswer: 14"
    parsed = parse_completion(text, 2)
    s, e = parsed.spans[1]
    assert text[s:e] == "Step 2: 14"


def test_check_steps_length_mismatch(p):
    with pytest.raises(ValueError):
        check_steps(p, [7])


def test_negative_values_parse():
    q = make(2, [Op("sub", 5)])  # 2 -> -3 (generator never does this, verifier must still work)
    assert verify(q, "Step 1: -3\nAnswer: -3").labels == [L.CORRECT]


def test_strict_parser_accepts_working_but_not_prose():
    from grpo_credit.verifier import parse_completion
    text = "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 14\nStep 3: 14 mod 5 = 4\nStep 4: -1 - 3 = -4\nAnswer: 4"
    assert parse_completion(text, 4, strict=True).steps == [7, 14, 4, -4]
    assert parse_completion("Step 1: so we get 7\nAnswer: 7", 1, strict=True).steps == [None]
    assert parse_completion("Step 1: 7\nAnswer: 7", 1, strict=True).steps == [7]
