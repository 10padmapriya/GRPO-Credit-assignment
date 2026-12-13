"""Evaluate one or more checkpoints on the official GSM8K test split.

This is an external-validity test only: GSM8K supplies final answers, not the exact
latent-state labels used by the synthetic credit-assignment experiments.

Example:
    python scripts/evaluate_gsm8k.py --models \
      base=checkpoints/warmup-self R0=runs/r0/model R2=runs/r2/model \
      --out results/gsm8k
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit.benchmarks import gsm8k_gold, gsm8k_prompt, predicted_answer  # noqa: E402
from grpo_credit.hf import pick_device  # noqa: E402
from grpo_credit.statistics import (  # noqa: E402
    bootstrap_mean_ci,
    mcnemar_exact,
    paired_bootstrap_difference,
)


class Evaluator:
    def __init__(self, path: str, device: str, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}

    def generate(self, prompts: list[str]) -> list[str]:
        chats = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        enc = self.tok(chats, return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=1.0,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tok.pad_token_id,
            )
        completions = []
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            end = next((i for i, token in enumerate(row) if token in self.eos), len(row))
            completions.append(self.tok.decode(row[:end], skip_special_tokens=True))
        return completions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint pairs")
    ap.add_argument("--n", type=int, default=0, help="deterministic subset size; 0 uses all")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    from datasets import load_dataset

    dataset = list(load_dataset("openai/gsm8k", "main", split="test"))
    indices = list(range(len(dataset)))
    random.Random(a.seed).shuffle(indices)
    if a.n:
        indices = indices[:a.n]
    examples = [(i, dataset[i]) for i in sorted(indices)]

    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({
        **vars(a),
        "out": str(a.out),
        "dataset": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "selected_indices": [i for i, _ in examples],
        "device": device,
    }, indent=2, default=str) + "\n")

    summary = {"models": {}, "comparisons": {}}
    by_model_rows = {}
    with (a.out / "predictions.jsonl").open("w") as predictions:
        for model_index, spec in enumerate(a.models):
            name, path = spec.split("=", 1)
            started = time.time()
            evaluator = Evaluator(path, device, a.max_new_tokens)
            rows = []
            for start in range(0, len(examples), a.batch):
                chunk = examples[start:start + a.batch]
                completions = evaluator.generate([gsm8k_prompt(ex["question"]) for _, ex in chunk])
                for (dataset_index, example), completion in zip(chunk, completions):
                    gold = gsm8k_gold(example["answer"])
                    prediction = predicted_answer(completion)
                    row = {
                        "model": name,
                        "dataset_index": dataset_index,
                        "question": example["question"],
                        "gold": gold,
                        "prediction": prediction,
                        "answer_correct": prediction == gold,
                        "completion": completion,
                    }
                    rows.append(row)
                    predictions.write(json.dumps(row) + "\n")
                predictions.flush()

            values = [row["answer_correct"] for row in rows]
            acc, lo, hi = bootstrap_mean_ci(values, seed=a.seed + model_index)
            by_model_rows[name] = rows
            summary["models"][name] = {
                "n": len(rows),
                "accuracy": acc,
                "ci_low": lo,
                "ci_high": hi,
                "parse_rate": sum(row["prediction"] is not None for row in rows) / len(rows),
                "seconds": round(time.time() - started, 1),
            }
            print(f"{name}: accuracy {acc:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
            del evaluator
            gc.collect()
            if device == "mps":
                import torch
                torch.mps.empty_cache()

    for pair_index, (left_name, right_name) in enumerate(itertools.combinations(by_model_rows, 2)):
        left = [row["answer_correct"] for row in by_model_rows[left_name]]
        right = [row["answer_correct"] for row in by_model_rows[right_name]]
        estimate, lo, hi = paired_bootstrap_difference(
            left, right, seed=a.seed + 10_000 + pair_index,
        )
        summary["comparisons"][f"{left_name}_minus_{right_name}"] = {
            "accuracy_difference": estimate,
            "ci_low": lo,
            "ci_high": hi,
            "mcnemar": mcnemar_exact(left, right),
        }

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
