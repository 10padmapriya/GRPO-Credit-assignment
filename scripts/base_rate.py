"""Measure how often the untrained base model solves each task setting.

Samples G completions per problem (a GRPO group) at the training temperature,
verifies every one, and reports answer accuracy, per-step accuracy, step labels and
the informative-group rate per reward variant. Sweeping --operands finds the operand
sizes that give the ~10% and ~50% base success rates the plan needs (E2).

Example (quick check on a laptop):
    python scripts/base_rate.py --n-steps 4 8 --operands 5 10 20 --n-problems 32 --samples 4

Outputs in --out: samples.jsonl (every completion + its verification), summary.csv,
and a printed table. Needs torch + transformers (pip install -e ".[train]").
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit import TaskConfig, generate_dataset, verify  # noqa: E402
from grpo_credit.hf import HFSampler, pick_device  # noqa: E402
from grpo_credit.stats import pick_operands, summarize  # noqa: E402



def fmt(x):
    return "  -  " if x is None else f"{x:5.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-steps", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--hard-op", choices=["mod"], default=None)
    ap.add_argument("--hard-pos", default="late")
    ap.add_argument("--operands", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--n-problems", type=int, default=64)
    ap.add_argument("--samples", type=int, default=8, help="G, samples per problem (GRPO group size)")
    ap.add_argument("--temperature", type=float, default=0.7, help="0 = greedy (then --samples should be 1)")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8, help="problems per generate() call")
    ap.add_argument("--top-p", type=float, default=None, help="default: the model's own setting; 1.0 = no limit")
    ap.add_argument("--top-k", type=int, default=None, help="default: the model's own setting; 0 = no limit")
    ap.add_argument("--repetition-penalty", type=float, default=None, help="1.0 = off")
    ap.add_argument("--no-step-count", action="store_true", help="old prompt, without the stop sentence")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/base_rate"))
    a = ap.parse_args(argv)

    hard_pos = int(a.hard_pos) if a.hard_pos.isdigit() else a.hard_pos
    device = pick_device(a.device)
    print(f"model {a.model} on {device}")
    sampler = HFSampler(a.model, device, a.dtype)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    acc_by = {}

    with (a.out / "samples.jsonl").open("w") as fs:
        for n_steps in a.n_steps:
            for m in a.operands:
                cfg = TaskConfig(n_steps=n_steps, hard_op=a.hard_op, hard_pos=hard_pos, max_operand=m)
                probs = generate_dataset(cfg, a.n_problems, seed=a.seed + 777, prefix=f"{cfg.tag()}-base")
                groups, t0 = [], time.time()
                for i in range(0, len(probs), a.batch_size):
                    chunk = probs[i:i + a.batch_size]
                    outs = sampler.sample([p.prompt(step_count=not a.no_step_count) for p in chunk], a.samples, a.temperature,
                                          a.max_new_tokens, seed=a.seed + i, top_p=a.top_p,
                                          top_k=a.top_k, repetition_penalty=a.repetition_penalty)
                    for p, comps in zip(chunk, outs):
                        g = [verify(p, c) for c in comps]
                        groups.append(g)
                        for c, r in zip(comps, g):
                            fs.write(json.dumps({"config": cfg.tag(), "completion": c, **r.to_dict()}) + "\n")
                st = summarize(probs, groups)
                acc_by[(n_steps, m)] = st.answer_acc
                rows.append({"config": cfg.tag(), "n_steps": n_steps, "max_operand": m, **st.row(),
                             "seconds": round(time.time() - t0, 1)})
                hs = fmt(st.hard_step_acc)
                print(f"{cfg.tag():<22} acc {st.answer_acc:5.2f}  pass@{a.samples} {st.pass_at_g:5.2f}  "
                      f"step1 {st.step_acc_by_pos[0]:5.2f}  step{n_steps} {st.step_acc_by_pos[-1]:5.2f}  "
                      f"hard {hs}  format-ok {st.format_ok:4.2f}  no-answer {st.no_answer_rate:4.2f}  extra {st.extra_step_rate:4.2f}  same {st.identical_groups:4.2f}  acc|format {st.acc_given_format_ok:4.2f}  "
                      f"informative R0 {st.informative_groups['R0']:4.2f} R2 {st.informative_groups['R2']:4.2f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)

    with (a.out / "summary.csv").open("w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))  # union, first-seen order
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("\nOperand size closest to each target base accuracy:")
    for n_steps in a.n_steps:
        picks = pick_operands({m: acc_by[(n_steps, m)] for m in a.operands})
        print(f"  {n_steps} steps: " + ", ".join(
            f"~{int(t * 100)}% -> max_operand {m} (measured {acc_by[(n_steps, m)]:.2f})" for t, m in picks.items()))
    print(f"wrote {a.out}/summary.csv and samples.jsonl")


if __name__ == "__main__":
    main()
