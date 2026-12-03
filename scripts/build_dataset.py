"""Write train / test JSONL splits for one task setting.

Each line: {"id", "prompt", "answer", "n_steps", "hard_steps", "problem_json"}.
``problem_json`` is what the reward function reads back during GRPO.

Example (E1 setting, hard step early):
    python scripts/build_dataset.py --n-steps 8 --hard-op mod --hard-pos early \
        --train 5000 --test 500 --out data/
Also writes a held-out test split at a chain length not used for training
when --heldout-steps is given (6 in the plan).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit import TaskConfig, generate_dataset, problem_key  # noqa: E402


def row(p):
    return {
        "id": p.id,
        "prompt": p.prompt(),
        "answer": p.answer,
        "n_steps": p.n_steps,
        "hard_steps": p.hard_steps,
        "problem_json": p.to_json(),
    }


def write(path: Path, problems):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in problems:
            f.write(json.dumps(row(p)) + "\n")
    return path


def summary(name, problems):
    ops = Counter(op.kind for p in problems for op in p.ops)
    mx = max(s for p in problems for s in p.states)
    mean_ans = sum(p.answer for p in problems) / len(problems)
    print(f"  {name:<14} n={len(problems):<6} ops={dict(ops)} max_state={mx} mean_answer={mean_ans:.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-steps", type=int, default=4)
    ap.add_argument("--hard-op", choices=["mod"], default=None)
    ap.add_argument("--hard-pos", default="late", help="early | late | step index")
    ap.add_argument("--max-operand", type=int, default=20)
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--heldout-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args(argv)

    hard_pos = int(a.hard_pos) if a.hard_pos.isdigit() else a.hard_pos
    cfg = TaskConfig(n_steps=a.n_steps, hard_op=a.hard_op, hard_pos=hard_pos, max_operand=a.max_operand)
    train = generate_dataset(cfg, a.train, seed=a.seed, prefix=f"{cfg.tag()}-train")
    test = generate_dataset(cfg, a.test, seed=a.seed + 10_000, prefix=f"{cfg.tag()}-test",
                            exclude={problem_key(p) for p in train})
    print(f"config {cfg.tag()}")
    summary("train", train)
    summary("test", test)
    write(a.out / cfg.tag() / "train.jsonl", train)
    write(a.out / cfg.tag() / "test.jsonl", test)

    if a.heldout_steps:
        hcfg = TaskConfig(n_steps=a.heldout_steps, hard_op=a.hard_op,
                          hard_pos=hard_pos if hard_pos in ("early", "late") else "late",
                          max_operand=a.max_operand)
        held = generate_dataset(hcfg, a.test, seed=a.seed + 20_000, prefix=f"{hcfg.tag()}-heldout")
        summary(f"heldout n={a.heldout_steps}", held)
        write(a.out / cfg.tag() / f"test_heldout_n{a.heldout_steps}.jsonl", held)
    print(f"wrote {a.out / cfg.tag()}/")


if __name__ == "__main__":
    main()
