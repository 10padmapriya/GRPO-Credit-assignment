"""Hand-made groups with known credit (plan Stage 2, item 3)."""

import pytest

from grpo_credit import Op, Problem, RewardConfig, verify
from grpo_credit.credit import group_credit, group_normalise, token_char_spans, token_credit


def make(start, ops):
    states = [start]
    for op in ops:
        states.append(op.apply(states[-1]))
    return Problem(id="t", start=start, ops=ops, states=states)


P = make(3, [Op("add", 4), Op("mul", 2), Op("add", 1)])  # 3 -> 7 -> 14 -> 15
GOOD = "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 14\nStep 3: 14 + 1 = 15\nAnswer: 15"
SLIP2 = "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 15\nStep 3: 15 + 1 = 16\nAnswer: 16"   # new error, carried
SLIP1 = "Step 1: 3 + 4 = 8\nStep 2: 8 * 2 = 16\nStep 3: 16 + 1 = 17\nAnswer: 17"
NOEND = "Step 1: 3 + 4 = 7\nStep 2: 7 * 2 = 14\nStep 3: 14 + 1 = 15"


def group(*texts):
    return [verify(P, t) for t in texts]


def test_normalise():
    assert group_normalise([1, 1, 1]) == [0, 0, 0]
    z = group_normalise([1, 0, 0, 0])
    assert z[0] == pytest.approx(3 ** 0.5, rel=1e-4) and sum(z) == pytest.approx(0, abs=1e-9)


def test_r0_is_plain_grpo():
    """R0: one number per answer, the group-normalised final-answer reward, on every token."""
    cr = group_credit(group(GOOD, SLIP2, SLIP1, NOEND), RewardConfig("R0"))
    expected = group_normalise([1, 0, 0, 0])
    for c, e in zip(cr, expected):
        assert c.outside == pytest.approx(e) and all(x == pytest.approx(e) for x in c.per_step)


def test_r2_step_credit_hand_computed():
    cr = group_credit(group(GOOD, SLIP2, SLIP1, NOEND), RewardConfig("R2"))
    a_out = group_normalise([1, 0, 0, 0])
    # true-value step scores; NOEND has no answer, so all its steps score 0
    s1 = group_normalise([1, 1, 0, 0])
    s2 = group_normalise([1, 0, 0, 0])
    s3 = group_normalise([1, 0, 0, 0])
    for i, c in enumerate(cr):
        assert c.outside == pytest.approx(0.5 * a_out[i])
        assert c.per_step == pytest.approx([0.5 * a_out[i] + 0.5 * s[i] for s in (s1, s2, s3)])
    # SLIP2's correct step 1 earns more than SLIP1's wrong step 1
    assert cr[1].per_step[0] > cr[2].per_step[0]


def test_r3_pays_carried_error():
    cr = group_credit(group(SLIP2, SLIP1), RewardConfig("R3"))
    # both carry their mistake correctly at step 3, so step 3 ties -> step part 0
    assert cr[0].per_step[2] == pytest.approx(cr[0].outside)
    # step 1: SLIP2 right, SLIP1 wrong
    assert cr[0].per_step[0] > cr[1].per_step[0]


def test_scalar_ablation_broadcasts_total_reward():
    results = group(GOOD, SLIP2, SLIP1, NOEND)
    cr = group_credit(results, RewardConfig("R2"), assignment="scalar")
    expected = group_normalise([c.total_reward for c in cr])
    for c, advantage in zip(cr, expected):
        assert c.outside == pytest.approx(advantage)
        assert c.per_step == pytest.approx([advantage] * P.n_steps)


def test_unknown_assignment_rejected():
    with pytest.raises(ValueError):
        group_credit(group(GOOD, SLIP2), RewardConfig("R2"), assignment="unknown")


def test_all_tie_gives_zero():
    for v in ["R0", "R2", "R3"]:
        cr = group_credit(group(GOOD, GOOD, GOOD), RewardConfig(v))
        assert all(c.outside == 0 and all(x == 0 for x in c.per_step) for c in cr)


def test_token_mapping():
    r = verify(P, SLIP2)
    pieces = ["Step", " 1", ": 3 + 4 = 7", "\n", "Step 2: 7 * 2 = 15", "\n",
              "Step 3: 15 + 1 = 16", "\nAnswer: 16"]
    assert "".join(pieces) == SLIP2
    cr = group_credit(group(GOOD, SLIP2), RewardConfig("R2"))[1]
    tc = token_credit(cr, r.parsed.spans, token_char_spans(pieces))
    assert tc[:3] == [cr.per_step[0]] * 3
    assert tc[3] == cr.outside          # the newline after step 1
    assert tc[4] == cr.per_step[1] and tc[6] == cr.per_step[2]
    assert tc[7] == cr.outside          # the answer line
