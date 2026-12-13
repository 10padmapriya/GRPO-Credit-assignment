"""Audit the exact deterministic synthetic splits used by confirmatory runs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from grpo_credit import TaskConfig, generate_dataset, problem_key  # noqa: E402
from grpo_credit.reproducibility import split_manifest  # noqa: E402
from train_grpo import warmup_keys  # noqa: E402


def describe(problems) -> dict:
    keys = [problem_key(p) for p in problems]
    answers = [p.answer for p in problems]
    all_states = [state for p in problems for state in p.states]
    operations = Counter(op.kind for p in problems for op in p.ops)
    operation_positions = Counter(
        f"{k}:{op.kind}"
        for p in problems
        for k, op in enumerate(p.ops, 1)
    )
    hard_positions = Counter(
        k
        for p in problems
        for k, op in enumerate(p.ops, 1)
        if op.kind == "mod"
    )
    trivial_mod = sum(
        p.states[k - 1] < 2 * op.arg
        for p in problems
        for k, op in enumerate(p.ops, 1)
        if op.kind == "mod"
    )
    invalid_transitions = sum(
        op.apply(p.states[k - 1]) != p.states[k]
        for p in problems
        for k, op in enumerate(p.ops, 1)
    )
    return {
        "n": len(problems),
        "unique_problem_keys": len(set(keys)),
        "duplicate_problem_keys": len(keys) - len(set(keys)),
        "operations": dict(sorted(operations.items())),
        "operation_positions": dict(sorted(operation_positions.items())),
        "hard_step_positions": dict(sorted(hard_positions.items())),
        "trivial_mod_steps": trivial_mod,
        "invalid_transitions": invalid_transitions,
        "state_min": min(all_states),
        "state_max": max(all_states),
        "answer_min": min(answers),
        "answer_median": statistics.median(answers),
        "answer_mean": statistics.mean(answers),
        "answer_max": max(answers),
        "unique_answers": len(set(answers)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-n", type=int, default=800)
    ap.add_argument("--dev-n", type=int, default=200)
    ap.add_argument("--test-n", type=int, default=500)
    ap.add_argument("--challenge-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--out", type=Path, default=Path("results/dataset_audit.json"))
    a = ap.parse_args(argv)

    task = TaskConfig(n_steps=8, hard_op="mod", hard_pos="early", max_operand=20)
    challenge_task = TaskConfig(n_steps=12, hard_op="mod", hard_pos="early", max_operand=20)
    excluded = warmup_keys()
    dev = generate_dataset(task, a.dev_n, 424_242, f"{task.tag()}-dev", excluded)
    excluded |= {problem_key(p) for p in dev}
    test = generate_dataset(task, a.test_n, 515_151, f"{task.tag()}-test", excluded)
    excluded |= {problem_key(p) for p in test}
    challenge = generate_dataset(
        challenge_task,
        a.challenge_n,
        626_262,
        f"{challenge_task.tag()}-challenge",
        excluded,
    )
    excluded |= {problem_key(p) for p in challenge}
    train = generate_dataset(
        task,
        a.train_n,
        1_000 + a.seed,
        f"{task.tag()}-train",
        excluded,
    )

    splits = {"train": train, "dev": dev, "test": test, "challenge": challenge}
    descriptions = {name: describe(problems) for name, problems in splits.items()}
    manifest = split_manifest(
        task.tag(),
        {
            "train": (1_000 + a.seed, train),
            "dev": (424_242, dev),
            "test": (515_151, test),
            "challenge": (626_262, challenge),
        },
    )

    for name, summary in descriptions.items():
        assert summary["duplicate_problem_keys"] == 0, name
        assert summary["invalid_transitions"] == 0, name
        assert summary["trivial_mod_steps"] == 0, name
        assert summary["state_min"] >= 0 and summary["state_max"] <= 10_000, name
        assert summary["hard_step_positions"] == {2: summary["n"]}, name
    assert all(count == 0 for count in manifest["overlap_counts"].values())

    report = {
        "task": task.tag(),
        "challenge_task": challenge_task.tag(),
        "training_rollouts_per_run": a.train_n * 8,
        "splits": descriptions,
        "overlap_counts": manifest["overlap_counts"],
        "fingerprints": {
            name: record["sha256"]
            for name, record in manifest["splits"].items()
        },
        "worst_case_95pct_accuracy_half_width": {
            "dev": 1.96 * math.sqrt(0.25 / a.dev_n),
            "test": 1.96 * math.sqrt(0.25 / a.test_n),
            "challenge": 1.96 * math.sqrt(0.25 / a.challenge_n),
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
