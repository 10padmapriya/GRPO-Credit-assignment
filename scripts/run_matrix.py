"""Print or execute the preregistered multi-seed experiment matrix.

The matrix includes the scalar/local ablation needed to distinguish richer reward
information from token-local assignment. Expensive runs execute sequentially so
they remain usable on the project's 16 GB machine.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


CONDITIONS = (
    ("R0", "local", "r0", 0.0),
    ("R2", "scalar", "r2_scalar", 0.0),
    ("R2", "local", "r2_local", 0.0),
    ("R3", "local", "r3_local", 0.0),
)


def commands(args) -> list[list[str]]:
    result = []
    conditions = list(CONDITIONS)
    if args.include_recovery:
        conditions.append(("R4", "local", "r4_recovery", 1.0))
    for seed in args.seeds:
        for reward, assignment, name, injection_fraction in conditions:
            out = args.out / f"{name}_seed{seed}"
            cmd = [
                sys.executable,
                "scripts/train_grpo.py",
                "--model", str(args.model),
                "--reward", reward,
                "--credit-assignment", assignment,
                "--injection-fraction", str(injection_fraction),
                "--algorithm", "grpo",
                "--clip-eps", str(args.clip_eps),
                "--policy-epochs", str(args.policy_epochs),
                "--kl-beta", str(args.kl_beta),
                "--lr", str(args.lr),
                "--updates", str(args.updates),
                "--problems", str(args.problems),
                "--group", str(args.group),
                "--micro-batch", str(args.micro_batch),
                "--generation-batch", str(args.generation_batch),
                "--eval-every", str(args.eval_every),
                "--eval-n", str(args.dev_n),
                "--test-n", str(args.test_n),
                "--challenge-n", str(args.challenge_n),
                "--challenge-steps", str(args.challenge_steps),
                "--seed", str(seed),
                "--device", str(args.device),
                "--out", str(out),
            ]
            if args.ref_model is not None:
                cmd.extend(["--ref-model", str(args.ref_model)])
            result.append(cmd)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--problems", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--generation-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--policy-epochs", type=int, default=2)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--dev-n", type=int, default=200)
    ap.add_argument("--test-n", type=int, default=500)
    ap.add_argument("--challenge-n", type=int, default=200)
    ap.add_argument("--challenge-steps", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("runs/confirmatory"))
    ap.add_argument("--model", default="checkpoints/warmup-self-colab-800",
                    help="policy checkpoint used by every matrix condition")
    ap.add_argument("--ref-model", default=None,
                    help="optional fixed reference checkpoint; defaults to --model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--include-recovery", action="store_true",
                    help="also run exploratory E5 R4 training on planted-error prefixes")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a condition when its final model/config.json already exists")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)

    for command in commands(args):
        out = Path(command[command.index("--out") + 1])
        if args.skip_existing and (out / "model" / "config.json").exists():
            print(f"skip completed {out}", flush=True)
            continue
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
