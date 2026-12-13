"""E4: plant a wrong step and see what each model does next.

For every problem in the fixed eval set, the assistant turn is prefilled with the true
steps 1..k-1 and a wrong value at step k (an arithmetic slip). The model continues
greedily from there, and each later step is labelled:

  recovered  - the model gets back to the true value at some later step, split into
               fixed  (wrote the true value although it does not follow from its own last
                       value, a real correction) and
               lucky  (worked correctly from the wrong value and landed on the truth anyway,
                       e.g. 33 mod 4 == 29 mod 4)
  carried    - every later step follows the planted mistake correctly (PROPAGATED)
  other      - neither (new mistakes on top of the planted one, or no steps)

The planted step is early (step 1), middle (step n/2) or late (step n-1).

Writes <out>/cases.jsonl (one row per model x point x problem, for paired comparisons)
and <out>/summary.json, and prints a table.

    python scripts/recovery_test.py --models base=checkpoints/warmup-self \
        R0=runs/main_r0/model R2=runs/main_r2/model R3=runs/main_r3/model --out results/recovery
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from grpo_credit import TaskConfig, generate_dataset, problem_key  # noqa: E402
from grpo_credit.hf import pick_device  # noqa: E402
from grpo_credit.inject import make_injection_cases, score_continuation  # noqa: E402
from train_grpo import warmup_keys  # noqa: E402

POINTS = ("early", "middle", "late")


class Continuer:
    def __init__(self, path: str, device: str, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device, self.max_new = torch, device, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        # fp32 to match how the training script evaluated
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}

    def prompt(self, question: str, prefix: str) -> str:
        chat = self.tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                            add_generation_prompt=True)
        return chat + prefix

    def continue_greedy(self, texts: list[str]) -> list[str]:
        torch = self.torch
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=False, temperature=None, top_k=None, top_p=None,
                                      repetition_penalty=1.0, max_new_tokens=self.max_new,
                                      pad_token_id=self.tok.pad_token_id)
        res = []
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            end = next((j for j, t in enumerate(row) if t in self.eos), len(row))
            res.append(self.tok.decode(row[:end], skip_special_tokens=True))
        return res


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    rec = sum(r["recovered"] for r in rows)
    fixed = sum(r["recovery_kind"] == "fixed" for r in rows)
    genuine = sum(r["genuine_correction"] for r in rows)
    false = sum(r["false_correction"] for r in rows)
    unverified = sum(r["unverified_correction"] for r in rows)
    car = sum(r["carried"] for r in rows)
    off_path_new_error = sum(r["off_path_new_error"] for r in rows)
    return {"n": n, "recovered": rec / n, "fixed": fixed / n, "lucky": (rec - fixed) / n,
            "genuine_correction": genuine / n, "false_correction": false / n,
            "unverified_correction": unverified / n,
            "carried": car / n, "other": (n - rec - car) / n,
            "off_path_new_error": off_path_new_error / n,
            "answer_correct": sum(r["answer_correct"] for r in rows) / n,
            "finished": sum(r["finished"] for r in rows) / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--n-steps", type=int, default=8)
    ap.add_argument("--hard-op", default="mod")
    ap.add_argument("--hard-pos", default="early")
    ap.add_argument("--max-operand", type=int, default=20)
    ap.add_argument("--n", type=int, default=200, help="problems (same fixed eval set as training)")
    ap.add_argument("--points", nargs="+", default=list(POINTS), choices=POINTS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0, help="seed for the planted wrong values")
    ap.add_argument("--dataset-seed", type=int, default=515_151,
                    help="must match train_grpo.py --test-seed for final evaluation")
    ap.add_argument("--dev-seed", type=int, default=424_242)
    ap.add_argument("--dev-n", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    device = pick_device(a.device)
    hard = None if a.hard_op == "none" else a.hard_op
    hard_pos = int(a.hard_pos) if a.hard_pos.isdigit() else a.hard_pos
    task = TaskConfig(n_steps=a.n_steps, hard_op=hard, hard_pos=hard_pos, max_operand=a.max_operand)
    excluded = warmup_keys()
    dev = generate_dataset(
        task,
        a.dev_n,
        seed=a.dev_seed,
        prefix=f"{task.tag()}-dev",
        exclude=excluded,
    )
    excluded |= {problem_key(p) for p in dev}
    probs = generate_dataset(
        task,
        a.n,
        seed=a.dataset_seed,
        prefix=f"{task.tag()}-test",
        exclude=excluded,
    )
    # same planted values for every model, so results are paired
    cases = {pt: make_injection_cases(probs, pt, seed=a.seed + i) for i, pt in enumerate(a.points)}

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**vars(a), "out": str(a.out), "task": task.tag()}, indent=1))
    fcases = (a.out / "cases.jsonl").open("w")
    summary: dict = {}

    for spec in a.models:
        name, path = spec.split("=", 1)
        t0 = time.time()
        m = Continuer(path, device, a.max_new_tokens)
        summary[name] = {}
        for pt in a.points:
            rows = []
            cs = cases[pt]
            for i in range(0, len(cs), a.batch):
                chunk = cs[i:i + a.batch]
                conts = m.continue_greedy([m.prompt(c.problem.prompt(), c.prefix) for c in chunk])
                for c, cont in zip(chunk, conts):
                    res, o = score_continuation(c, cont)
                    row = {"model": name, "point": pt, "id": c.problem.id, "k": c.k, "wrong": c.wrong,
                           "true": c.problem.states[c.k], "recovered": o.recovered,
                           "recovery_step": o.recovery_step, "recovery_kind": o.recovery_kind,
                           "genuine_correction": o.genuine_correction,
                           "false_correction": o.false_correction,
                           "unverified_correction": o.unverified_correction,
                           "carried": o.stayed_consistent,
                           "off_path_new_error": "new_error" in o.labels_after,
                           "answer_correct": o.answer_correct, "finished": res.finished,
                           "labels_after": o.labels_after, "continuation": cont}
                    rows.append(row)
                    fcases.write(json.dumps(row) + "\n")
            fcases.flush()
            summary[name][pt] = summarise(rows)
            s = summary[name][pt]
            print(f"[{name} {pt:6s} k={cs[0].k}] recovered {s['recovered']:.3f} (fixed {s['fixed']:.3f}) carried {s['carried']:.3f} "
                  f"other {s['other']:.3f} answer {s['answer_correct']:.3f} finished {s['finished']:.3f}",
                  flush=True)
        print(f"{name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        del m
        gc.collect()
        if device == "mps":
            import torch
            torch.mps.empty_cache()

    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nmodel   point   recovered  fixed  lucky  carried  other  answer")
    for name, by in summary.items():
        for pt, s in by.items():
            print(f"{name:7s} {pt:7s} {s['recovered']:9.3f} {s['fixed']:6.3f} {s['lucky']:6.3f} {s['carried']:8.3f} {s['other']:6.3f} "
                  f"{s['answer_correct']:7.3f}")


if __name__ == "__main__":
    main()
