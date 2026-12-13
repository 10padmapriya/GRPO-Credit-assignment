import random

import pytest

from grpo_credit import Op, Problem, TaskConfig, generate_dataset, problem_key, verify
from grpo_credit.reproducibility import split_manifest


@pytest.mark.parametrize("n_steps", [2, 4, 6, 8])
@pytest.mark.parametrize("hard_op,hard_pos", [(None, "late"), ("mod", "early"), ("mod", "late")])
def test_states_are_consistent_and_bounded(n_steps, hard_op, hard_pos):
    cfg = TaskConfig(n_steps=n_steps, hard_op=hard_op, hard_pos=hard_pos)
    for p in generate_dataset(cfg, 200, seed=1):
        assert p.n_steps == n_steps and len(p.states) == n_steps + 1
        for k, op in enumerate(p.ops, 1):
            assert op.apply(p.states[k - 1]) == p.states[k]
        assert all(0 <= s <= cfg.max_value for s in p.states)
        expected_hard = [] if hard_op is None else [cfg.hard_step_index()]
        assert p.hard_steps == expected_hard


def test_hard_position():
    assert TaskConfig(n_steps=8, hard_op="mod", hard_pos="early").hard_step_index() == 2
    assert TaskConfig(n_steps=8, hard_op="mod", hard_pos="late").hard_step_index() == 8
    assert TaskConfig(n_steps=8, hard_op="mod", hard_pos=5).hard_step_index() == 5
    with pytest.raises(ValueError):
        TaskConfig(n_steps=4, hard_op="mod", hard_pos=9)


def test_mod_step_is_never_trivial():
    cfg = TaskConfig(n_steps=8, hard_op="mod", hard_pos="early")
    for p in generate_dataset(cfg, 300, seed=2):
        k = p.hard_steps[0]
        assert p.states[k - 1] >= 2 * p.ops[k - 1].arg  # the remainder actually changes the value
        assert p.states[k] != p.states[k - 1]


def test_same_seed_same_data_different_seed_different_data():
    cfg = TaskConfig(n_steps=4)
    a = [p.to_dict() for p in generate_dataset(cfg, 50, seed=7)]
    b = [p.to_dict() for p in generate_dataset(cfg, 50, seed=7)]
    c = [p.to_dict() for p in generate_dataset(cfg, 50, seed=8)]
    assert a == b and a != c


def test_problems_unique_and_exclude_keeps_splits_disjoint():
    cfg = TaskConfig(n_steps=4)
    train = generate_dataset(cfg, 500, seed=0)
    keys = {problem_key(p) for p in train}
    assert len(keys) == 500
    test = generate_dataset(cfg, 200, seed=1, exclude=keys)
    assert not keys & {problem_key(p) for p in test}


def test_split_manifest_is_deterministic_and_reports_overlap():
    cfg = TaskConfig(n_steps=4)
    dev = generate_dataset(cfg, 5, seed=10)
    test = generate_dataset(cfg, 5, seed=11, exclude={problem_key(p) for p in dev})
    first = split_manifest(cfg.tag(), {"dev": (10, dev), "test": (11, test)})
    second = split_manifest(cfg.tag(), {"dev": (10, dev), "test": (11, test)})
    assert first == second
    assert first["overlap_counts"]["dev:test"] == 0
    assert len(first["splits"]["test"]["sha256"]) == 64


def test_operand_knob_changes_magnitude():
    small = generate_dataset(TaskConfig(n_steps=4, max_operand=5), 200, seed=0)
    big = generate_dataset(TaskConfig(n_steps=4, max_operand=50), 200, seed=0)
    mean = lambda ps: sum(op.arg for p in ps for op in p.ops) / (4 * len(ps))
    assert mean(big) > 2 * mean(small)


def test_prompt_lists_everything_needed_to_recompute():
    p = generate_dataset(TaskConfig(n_steps=6, hard_op="mod"), 1, seed=3)[0]
    prompt = p.prompt()
    task = prompt.split("Now solve this one.")[1]  # after the format example
    assert f"Start with {p.start}." in task
    for k, op in enumerate(p.ops, 1):
        assert f"Step {k}: {op.describe()}." in task
    assert "Example" not in p.prompt(example=False)


def test_reference_solution_verifies_perfectly():
    for p in generate_dataset(TaskConfig(n_steps=8, hard_op="mod", hard_pos="early"), 100, seed=4):
        r = verify(p, p.reference_solution())
        assert r.answer_correct and r.all_steps_correct


def test_json_roundtrip():
    p = generate_dataset(TaskConfig(n_steps=4, hard_op="mod"), 1, seed=5)[0]
    q = Problem.from_json(p.to_json())
    assert q.to_dict() == p.to_dict() and q.ops == p.ops


def test_bad_configs():
    with pytest.raises(ValueError):
        TaskConfig(hard_op="sqrt")
    with pytest.raises(ValueError):
        TaskConfig(max_operand=2)


def test_worked_format():
    from grpo_credit import render_worked
    p = Problem(id="w", start=6, ops=[Op("add", 2), Op("mul", 3), Op("mod", 5)], states=[6, 8, 24, 4])
    assert p.reference_solution() == "Step 1: 6 + 2 = 8\nStep 2: 8 * 3 = 24\nStep 3: 24 mod 5 = 4\nAnswer: 4"
    assert Op("sub", 3).equation(10) == "10 - 3 = 7"
    assert render_worked(p, [8, None, 4], 4) is None
    # the prompt's example solution is itself a valid worked solution
    assert "Step 2: 8 * 3 = 24" in p.prompt()
