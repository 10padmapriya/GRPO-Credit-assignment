import pytest

from grpo_credit import Op, Problem, verify
from grpo_credit.stats import informative, pick_operands, summarize


def make(pid, start, ops):
    states = [start]
    for op in ops:
        states.append(op.apply(states[-1]))
    return Problem(id=pid, start=start, ops=ops, states=states)


@pytest.fixture
def setup():
    a = make("a", 3, [Op("add", 4), Op("mod", 5)])   # 3 -> 7 -> 2
    b = make("b", 10, [Op("sub", 2), Op("mod", 3)])  # 10 -> 8 -> 2
    groups = [
        [verify(a, "Step 1: 7\nStep 2: 2\nAnswer: 2"),   # all correct
         verify(a, "Step 1: 8\nStep 2: 3\nAnswer: 3")],  # new error, propagated
        [verify(b, "Step 1: 9\nStep 2: 9\nAnswer: 9"),   # two new errors
         verify(b, "nothing parseable")],                # all missing
    ]
    return [a, b], groups


def test_summary_numbers(setup):
    probs, groups = setup
    s = summarize(probs, groups)
    assert s.answer_acc == 0.25
    assert s.pass_at_g == 0.5
    assert s.step_acc_by_pos == [0.25, 0.25]
    assert s.hard_step_acc == 0.25 and s.easy_step_acc == 0.25
    assert s.label_shares == {"correct": 0.25, "new_error": 0.625, "propagated": 0.125, "recovery": 0.0}
    assert s.parse_fail_rate == 0.25
    assert s.no_answer_rate == 0.25
    assert s.format_ok == 0.75 and s.acc_given_format_ok == pytest.approx(1 / 3)
    assert s.right_answer_wrong_step == 0.0
    assert s.full_equation_acc == 0.0 and s.all_equations_correct == 0.0
    assert s.equation_parse_rate == 0.0
    assert s.equation_arithmetic_acc is None
    assert s.equation_operation_acc is None
    assert s.equation_chain_acc is None
    assert s.verified_correction_rate == 0.0
    assert s.off_path_new_error_rate == 0.5


def test_informative_groups(setup):
    probs, groups = setup
    s = summarize(probs, groups)
    # group a has one right and one wrong answer; group b is all wrong -> R0 sees only half
    assert s.informative_groups["R0"] == 0.5
    # R3 also separates nothing in group b (both score 0), and group a differs
    assert s.informative_groups["R3"] == 0.5


def test_step_rewards_rescue_all_wrong_groups():
    p = make("c", 3, [Op("add", 4), Op("mul", 2), Op("add", 1)])  # 3 -> 7 -> 14 -> 15
    g = [verify(p, "Step 1: 7\nStep 2: 15\nStep 3: 16\nAnswer: 16"),
         verify(p, "Step 1: 8\nStep 2: 16\nStep 3: 17\nAnswer: 17")]
    s = summarize([p], [g])
    assert s.answer_acc == 0.0
    assert s.informative_groups["R0"] == 0.0  # outcome-only: zero gradient
    assert s.informative_groups["R2"] == 1.0  # step reward still ranks the two samples


def test_row_is_flat(setup):
    row = summarize(*setup).row()
    assert row["step1_acc"] == 0.25 and row["label_new_error"] == 0.625 and "informative_R0" in row


def test_validation(setup):
    probs, groups = setup
    with pytest.raises(ValueError):
        summarize(probs, groups[:1])
    with pytest.raises(ValueError):
        summarize([probs[0], make("d", 1, [Op("add", 1)])], groups)


def test_informative_and_pick():
    assert not informative([1.0]) and not informative([0.5, 0.5]) and informative([0.0, 1.0])
    assert pick_operands({5: 0.8, 10: 0.45, 20: 0.12, 50: 0.01}) == {0.10: 20, 0.50: 10}
    assert pick_operands({}) == {}
