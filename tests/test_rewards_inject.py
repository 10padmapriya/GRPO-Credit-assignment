import random

import pytest

from grpo_credit import (
    Op, Problem, RewardConfig, TaskConfig, generate_dataset, make_injection_cases,
    make_trl_reward_fn, reward, score_continuation, verify, wrong_value,
)
from grpo_credit.inject import injected_prefix, injection_point


def make(start, ops):
    states = [start]
    for op in ops:
        states.append(op.apply(states[-1]))
    return Problem(id="t", start=start, ops=ops, states=states)


@pytest.fixture
def p3():
    return make(3, [Op("add", 4), Op("mul", 2), Op("add", 1)])  # 3 -> 7 -> 14 -> 15


def steps(variant, p, text, **kw):
    return reward(verify(p, text), RewardConfig(variant=variant, **kw)).steps


# ---- reward variants ------------------------------------------------------------

def test_variants_on_propagated_chain(p3):
    text = "Step 1: 7\nStep 2: 15\nStep 3: 16\nAnswer: 16"  # new error at 2, propagated at 3
    assert steps("R1", p3, text) == [1, 0, 0]
    assert steps("R2", p3, text) == [1, 0, 0]
    assert steps("R3", p3, text) == [1, 0, 1]  # R3 pays for following its own mistake


def test_variants_on_recovery(p3):
    text = "Step 1: 7\nStep 2: 15\nStep 3: 15\nAnswer: 15"  # error at 2, back on path at 3
    assert steps("R1", p3, text) == [1, 0, 0]  # prefix ignores everything after the first error
    assert steps("R2", p3, text) == [1, 0, 1]
    assert steps("R3", p3, text) == [1, 0, 0]  # 15 is not 15 + 1, so conditional fails
    assert steps("R4", p3, text, recovery_bonus=0.5) == [1, 0, 1.5]


def test_mixing_and_outcome_only(p3):
    text = "Step 1: 7\nStep 2: 15\nStep 3: 15\nAnswer: 15"
    r0 = reward(verify(p3, text), RewardConfig("R0"))
    assert r0.total == 1.0 and r0.outcome == 1.0
    r2 = reward(verify(p3, text), RewardConfig("R2", outcome_weight=0.5))
    assert r2.total == pytest.approx(0.5 * 1 + 0.5 * (2 / 3))


def test_perfect_solution_gets_one_under_every_variant(p3):
    text = p3.reference_solution()
    for v in ["R0", "R1", "R2", "R3", "R4"]:
        assert reward(verify(p3, text), RewardConfig(v)).total == pytest.approx(1.0)


def test_bad_reward_config():
    with pytest.raises(ValueError):
        RewardConfig("R9")
    with pytest.raises(ValueError):
        RewardConfig("R2", outcome_weight=1.5)


def test_trl_reward_fn_accepts_strings_and_chat(p3):
    fn = make_trl_reward_fn(RewardConfig("R2"))
    good = p3.reference_solution()
    out = fn(
        prompts=["x", "x"],
        completions=[good, [{"role": "assistant", "content": "Step 1: 8\nAnswer: 0"}]],
        problem_json=[p3.to_json(), p3.to_json()],
    )
    assert out[0] == pytest.approx(1.0) and out[1] == pytest.approx(0.0)


# ---- error injection -----------------------------------------------------------

def test_wrong_value_never_true_or_negative():
    rng = random.Random(0)
    for true in [0, 1, 5, 100, 9999]:
        for _ in range(200):
            v = wrong_value(true, rng)
            assert v != true and v >= 0


def test_prefix_has_wrong_value_only_at_k(p3):
    prefix = injected_prefix(p3, 2, 20)
    assert prefix.splitlines()[1].endswith("= 20") and prefix.endswith("\n")
    r = verify(p3, prefix)
    assert r.labels[:2] == ["correct", "new_error"]


def test_injection_points():
    p = make(1, [Op("add", 1)] * 8)
    assert [injection_point(p, w) for w in ["early", "middle", "late"]] == [1, 4, 7]


def test_score_continuation_recovered(p3):
    case = make_injection_cases([p3], "middle", seed=0)[0]  # k = 1 for 3 steps
    assert case.k == 1
    _, out = score_continuation(case, "Step 2: 14\nStep 3: 15\nAnswer: 15")
    assert out.recovered and out.recovery_step == 2 and out.answer_correct
    assert out.labels_after == ["recovery", "correct"]
    assert out.recovery_kind == "fixed" and out.unverified_correction


def test_recovery_equation_distinguishes_genuine_and_false_correction(p3):
    case = make_injection_cases([p3], "middle", seed=0)[0]
    _, genuine = score_continuation(
        case, "Step 2: 7 * 2 = 14\nStep 3: 14 + 1 = 15\nAnswer: 15",
    )
    assert genuine.genuine_correction
    assert not genuine.false_correction and not genuine.unverified_correction

    _, false = score_continuation(
        case, "Step 2: 999 * 2 = 14\nStep 3: 14 + 1 = 15\nAnswer: 15",
    )
    assert false.false_correction
    assert not false.genuine_correction and not false.unverified_correction


def test_score_continuation_stayed_consistent(p3):
    case = make_injection_cases([p3], "early", seed=0)[0]
    w = case.wrong
    cont = f"Step 2: {w * 2}\nStep 3: {w * 2 + 1}\nAnswer: {w * 2 + 1}"
    _, out = score_continuation(case, cont)
    assert not out.recovered and out.stayed_consistent and not out.answer_correct


def test_injection_cases_on_generated_data():
    ps = generate_dataset(TaskConfig(n_steps=8, hard_op="mod", hard_pos="late"), 50, seed=0)
    for case in make_injection_cases(ps, "late", seed=1):
        r = verify(case.problem, case.prefix)
        assert r.labels[case.k - 1] == "new_error"
        assert all(lab == "correct" for lab in r.labels[: case.k - 1])


def test_injected_prefix_shows_working_and_slip():
    from grpo_credit import Op, Problem, injected_prefix
    p = Problem(id="i", start=3, ops=[Op("add", 4), Op("mul", 2), Op("add", 1)], states=[3, 7, 14, 15])
    assert injected_prefix(p, 2, 16) == "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 16\n"


# ---- unfinished answers and the stop sentence -----------------------------------

@pytest.mark.parametrize("variant", ["R0", "R1", "R2", "R3", "R4"])
@pytest.mark.parametrize("tail", ["", "Step 4: 15 + 1 = 16\nStep 5: 16 + 1 = 17", "Answer: ?"])
def test_unfinished_scores_zero(p3, variant, tail):
    text = p3.reference_solution().split("Answer")[0] + tail  # every step right, no answer
    out = reward(verify(p3, text), RewardConfig(variant))
    assert out.total == 0 and out.steps == [0, 0, 0]


def test_finished_with_wrong_answer_keeps_step_credit(p3):
    text = p3.reference_solution().split("Answer")[0] + "Answer: 99"
    assert reward(verify(p3, text), RewardConfig("R2")).total == pytest.approx(0.5)


def test_extra_steps_counted(p3):
    base = p3.reference_solution()
    assert verify(p3, base).parsed.n_extra == 0
    assert verify(p3, base.replace("Answer", "Step 4: 1\nStep 5: 2\nAnswer")).parsed.n_extra == 2


def test_prompt_states_step_count(p3):
    s = "This problem has 3 steps. After Step 3, write the Answer line."
    assert p3.prompt().endswith(s) and s not in p3.prompt(step_count=False)
