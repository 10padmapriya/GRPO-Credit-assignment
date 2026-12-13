from grpo_credit import TaskConfig, generate_dataset, verify
from scripts.train_grpo import continuation_step_spans, recovery_prefixes


def test_recovery_prefix_selection_is_deterministic_and_valid():
    problems = generate_dataset(
        TaskConfig(n_steps=8, hard_op="mod", hard_pos="early"),
        5,
        seed=17,
    )
    first = recovery_prefixes(problems, 1.0, ["early", "middle", "late"], seed=9)
    second = recovery_prefixes(problems, 1.0, ["early", "middle", "late"], seed=9)
    assert first == second
    for problem, row in zip(problems, first):
        assert row["prefix"] and row["wrong"] != problem.states[row["k"]]
        result = verify(problem, row["prefix"])
        assert result.labels[row["k"] - 1].value == "new_error"


def test_zero_injection_fraction_has_no_prefixes():
    problems = generate_dataset(TaskConfig(n_steps=4), 3, seed=2)
    assert all(not row["prefix"] for row in recovery_prefixes(
        problems, 0.0, ["early"], seed=0,
    ))


def test_continuation_spans_drop_prefix_steps_and_shift_generated_steps():
    assert continuation_step_spans(
        [(0, 10), (11, 25), None],
        prefix_length=11,
    ) == [None, (0, 14), None]
