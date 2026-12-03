from grpo_credit import Op, Problem, verify
from grpo_credit.verifier import parse_blocks, render_strict
from grpo_credit.warmup import WARMUP_STEPS, reference_example, self_example, warmup_problems


def make(start, ops):
    states = [start]
    for op in ops:
        states.append(op.apply(states[-1]))
    return Problem(id="t", start=start, ops=ops, states=states)


P = make(9, [Op("mul", 4), Op("add", 8), Op("add", 6)])  # 9 -> 36 -> 44 -> 50

HEADINGS = """Sure! Let's start with 9.

### Step 1: Multiply by 4
\\[ 9 \\times 4 = 36 \\]

### Step 2: Add 8
\\[ 36 + 8 = 44 \\]

### Step 3: Add 6
\\[ 44 + 6 = 50 \\]

**Answer:** 50"""

RESTATED = """**Step 1:** Multiply by 4.
9 * 4 = 36
So, **Step 1: 36**

**Step 2:** Add 8.
36 + 8 = 44
So, **Step 2: 44**

**Step 3:** Add 6.
So, **Step 3: 50**
Answer: 50"""


def test_block_parser_reads_result_under_heading():
    b = parse_blocks(HEADINGS, 3)
    assert b.steps == [36, 44, 50] and b.answer == 50
    # the strict line parser reads the operand instead
    assert verify(P, HEADINGS).parsed.steps == [4, 8, 6]


def test_block_parser_ignores_restated_heading_for_same_step():
    assert parse_blocks(RESTATED, 3).steps == [36, 44, 50]


def test_block_parser_heading_only_reads_operand():
    assert parse_blocks("Step 1: Multiply by 4\nStep 2: Add 8\nAnswer: 3", 2).steps == [4, 8]


def test_block_parser_answer_on_next_line():
    assert parse_blocks("Step 1: 36\n**Answer:**\n36", 1).answer == 36


def test_block_parser_missing():
    b = parse_blocks("Step 2: 5 + 1 = 6", 3)
    assert b.steps == [None, 6, None] and b.answer is None


def test_render_strict():
    assert render_strict([1, 2], 2) == "Step 1: 1\nStep 2: 2\nAnswer: 2"
    assert render_strict([1, None], 2) is None and render_strict([1, 2], None) is None


def test_self_example_keeps_model_values_even_when_wrong():
    wrong = HEADINGS.replace("44 + 6 = 50", "44 + 6 = 51").replace("**Answer:** 50", "**Answer:** 51")
    ex = self_example(P, wrong)
    assert ex["completion"] == "Step 1: 9 * 4 = 36\nStep 2: 36 + 8 = 44\nStep 3: 44 + 6 = 51\nAnswer: 51"
    assert not ex["answer_correct"] and abs(ex["step_acc"] - 2 / 3) < 1e-9
    # the rewritten text parses perfectly with the strict parser
    assert verify(P, ex["completion"], strict=True).parsed.n_missing == 0


def test_self_example_drops_unreadable():
    assert self_example(P, "I am not sure.") is None


def test_reference_example():
    ex = reference_example(P)
    assert ex["completion"] == P.reference_solution() and ex["answer_correct"]


def test_warmup_mix_excludes_heldout_length_and_is_deterministic():
    a = warmup_problems(300, seed=1)
    assert {p.n_steps for p in a} <= set(WARMUP_STEPS) and 6 not in {p.n_steps for p in a}
    assert any(p.hard_steps for p in a) and any(not p.hard_steps for p in a)
    assert [p.to_dict() for p in a] == [p.to_dict() for p in warmup_problems(300, seed=1)]


def test_self_example_working_starts_from_models_own_previous_value():
    # model wrote 37 at step 1 (wrong), then correctly added 8 to it
    ex = self_example(P, "Step 1: 37\nStep 2: 45\nStep 3: 51\nAnswer: 51")
    assert ex["completion"].splitlines()[1] == "Step 2: 37 + 8 = 45"
    labels = [lab.value for lab in verify(P, ex["completion"], strict=True).labels]
    assert labels == ["new_error", "propagated", "propagated"]


def test_long_warmup_problems():
    from grpo_credit.warmup import LONG_OPERANDS, LONG_STEPS
    ps = warmup_problems(50, seed=3, steps=LONG_STEPS, operands=LONG_OPERANDS, prefix="warmup-long")
    assert {p.n_steps for p in ps} <= {12, 16} and ps[0].id == "warmup-long-0"
