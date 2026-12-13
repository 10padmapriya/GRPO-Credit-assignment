"""Format warm-up: a short supervised fine-tune so the model writes "Step k: <number>"
lines reliably before GRPO. Every reward variant then starts from this checkpoint.

    python scripts/sft_warmup.py --source self --n-examples 800 --out checkpoints/warmup-self

1. Build data (cached in data/warmup/<source>.jsonl; --rebuild to redo):
   "self" samples the base model on a mixed set of problems and rewrites its own
   answers in the worked format; by default only its fully correct ones; "reference" uses the
   generator's correct solutions. See grpo_credit/warmup.py.
2. Full fine-tune with loss on the completion tokens only (AdamW, linear warm-up and decay).
   Embeddings are frozen by default to save memory.
3. Save the model + tokenizer (bf16) and warmup_meta.json to --out.

Then re-measure with: python scripts/base_rate.py --model checkpoints/warmup-self ...
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit.hf import HFSampler, pick_device  # noqa: E402
from grpo_credit.warmup import (  # noqa: E402
    LONG_OPERANDS, LONG_STEPS, reference_example, self_example, warmup_problems)


def fully_correct(r: dict) -> bool:
    return r["answer_correct"] and r["step_acc"] == 1.0


def selected_rows(rows: list[dict], keep: str) -> list[dict]:
    return [r for r in rows if fully_correct(r)] if keep == "correct" else rows


def build_self(a, device) -> list[dict]:
    sampler = HFSampler(a.model, device, "auto")
    # Correct-only data needs extra candidates because some readable generations
    # contain an incorrect answer or intermediate state.
    oversample = 3.2 if a.keep == "correct" else 1.6
    problems = warmup_problems(
        int(a.n_examples / a.samples_per_problem * oversample) + 8,
        seed=a.seed + 50_000,
    )
    partial = a.data_dir / "self_build.partial.jsonl"
    progress = a.data_dir / "self_build.progress.json"
    signature = {
        "model": str(a.model),
        "n_examples": a.n_examples,
        "samples_per_problem": a.samples_per_problem,
        "seed": a.seed,
        "max_new_tokens": a.max_new_tokens,
    }
    out, processed = [], 0
    if not a.rebuild and partial.exists() and progress.exists():
        state = json.loads(progress.read_text())
        if state.get("signature") == signature:
            out = [json.loads(line) for line in partial.open()]
            processed = state["processed_problems"]
            print(f"resuming self warm-up at problem {processed}, {len(out)} usable rows")
    if a.rebuild or processed == 0:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text("")
        progress.write_text(json.dumps({
            "signature": signature,
            "processed_problems": 0,
            "usable_rows": 0,
        }, indent=2))

    t0 = time.time()
    for i in range(processed, len(problems), a.gen_batch):
        chunk = problems[i:i + a.gen_batch]
        groups = sampler.sample([p.prompt() for p in chunk], a.samples_per_problem, 0.7, a.max_new_tokens, seed=a.seed + i)
        new_rows = []
        for p, comps in zip(chunk, groups):
            for c in comps:
                ex = self_example(p, c)
                if ex is not None:
                    out.append(ex)
                    new_rows.append(ex)
        with partial.open("a") as f:
            for row in new_rows:
                f.write(json.dumps(row) + "\n")
        state = {
            "signature": signature,
            "processed_problems": i + len(chunk),
            "usable_rows": len(out),
            "selected_rows": len(selected_rows(out, a.keep)),
        }
        tmp = progress.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(progress)
        print(
            f"  sampled {i + len(chunk)}/{len(problems)} problems, "
            f"{len(out)} readable, {len(selected_rows(out, a.keep))} selected "
            f"({time.time() - t0:.0f}s this session)",
            flush=True,
        )
        if len(selected_rows(out, a.keep)) >= a.n_examples:
            break
    del sampler
    gc.collect()
    kept = selected_rows(out, a.keep)
    if len(kept) < a.n_examples:
        raise RuntimeError(
            f"generated only {len(kept)}/{a.n_examples} selected warm-up examples"
        )
    return kept[:a.n_examples]


def build_long(a, device) -> list[dict]:
    """Fully correct 12- and 16-step solutions sampled from --long-from (usually the
    first warm-up checkpoint, since the base model rarely gets these right). Cached in
    data/warmup/self_long.jsonl."""
    path = a.data_dir / "self_long.jsonl"
    if path.exists() and not a.rebuild:
        rows = [json.loads(l) for l in path.open()]
        print(f"using cached {path} ({len(rows)} rows)")
        return rows
    print(f"sampling long chains from {a.long_from}")
    sampler = HFSampler(str(a.long_from), device, "auto")
    problems = warmup_problems(a.long_problems, seed=a.seed + 70_000, steps=LONG_STEPS,
                               operands=LONG_OPERANDS, prefix="warmup-long")
    rows, t0 = [], time.time()
    for i in range(0, len(problems), a.gen_batch):
        chunk = problems[i:i + a.gen_batch]
        groups = sampler.sample([p.prompt() for p in chunk], a.samples_per_problem, 0.7, a.long_max_new_tokens, seed=a.seed + 70_000 + i)
        for p, comps in zip(chunk, groups):
            for c in comps:
                ex = self_example(p, c)
                if ex is not None and fully_correct(ex):
                    rows.append(ex)
        print(f"  sampled {i + len(chunk)}/{len(problems)} long problems, {len(rows)} fully correct ({time.time() - t0:.0f}s)", flush=True)
    del sampler
    gc.collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def build_data(a, device) -> list[dict]:
    path = a.data_dir / f"{a.source}.jsonl"
    if path.exists() and not a.rebuild:
        rows = [json.loads(l) for l in path.open()]
        kept = selected_rows(rows, a.keep) if a.source == "self" else rows
        if len(kept) >= a.n_examples:
            print(f"using cached {path} ({len(kept)} selected rows)")
            return kept[:a.n_examples]
    print(f"building {a.source} warm-up data")
    if a.source == "self":
        rows = build_self(a, device)
    else:
        rows = [reference_example(p) for p in warmup_problems(a.n_examples, seed=a.seed + 50_000)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def encode(tok, prompt: str, completion: str, max_len: int):
    p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[:max_len]
    labels = ([-100] * len(p_ids) + c_ids)[:max_len]
    return ids, labels


def train(a, rows, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    if a.grad_checkpointing:
        # non-reentrant: with frozen embeddings the reentrant version silently gives the
        # transformer layers no gradients (their inputs don't require grad)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    if a.train_top_layers is not None:
        # format is a surface behaviour; training only the top layers cuts optimizer and
        # gradient memory roughly in proportion (a full fp32 run swaps on a 16 GB Mac)
        layers = model.model.layers
        for layer in layers[:len(layers) - a.train_top_layers]:
            layer.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in params) / 1e6:.0f}M")

    data = [encode(tok, r["prompt"], r["completion"], a.max_len) for r in rows]
    rng = random.Random(a.seed)
    micro = a.micro_batch
    steps_per_epoch = math.ceil(len(data) / (micro * a.grad_accum))
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    model.train()
    log, step, t0 = [], 0, time.time()
    for epoch in range(a.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        batches = [order[i:i + micro] for i in range(0, len(order), micro)]
        for bi, b in enumerate(batches):
            L = max(len(data[i][0]) for i in b)
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            lab = torch.full((len(b), L), -100, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for j, i in enumerate(b):
                x, y = data[i]
                ids[j, :len(x)] = torch.tensor(x)
                lab[j, :len(y)] = torch.tensor(y)
                att[j, :len(x)] = 1
            out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
            (out.loss / a.grad_accum).backward()
            if step == 0 and bi == 0:
                probe = model.model.layers[-1].self_attn.q_proj.weight.grad
                if probe is None or probe.abs().sum().item() == 0:
                    raise RuntimeError("transformer layers received no gradient; check checkpointing/freezing")
            if (bi + 1) % a.grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log.append({"step": step, "loss": out.loss.item(), "lr": sched.get_last_lr()[0]})
                if step % a.log_every == 0 or step == total:
                    print(f"  step {step}/{total}  loss {out.loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)

    # free optimizer state and move to CPU before casting: casting on MPS next to the
    # optimizer state ran out of memory and lost a finished run
    del opt, sched, params, out
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    model = model.to("cpu")
    model.config.use_cache = True
    a.out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(a.out)
    model.to(torch.bfloat16).save_pretrained(a.out)
    return log, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--source", choices=["self", "reference"], default="self")
    ap.add_argument("--n-examples", type=int, default=800)
    ap.add_argument("--keep", choices=["correct", "all"], default="correct",
                    help="self source: keep only fully correct solutions (default) or all readable ones")
    ap.add_argument("--long-from", type=Path, default=None,
                    help="also add fully correct 12/16-step solutions sampled from this model")
    ap.add_argument("--long-problems", type=int, default=320)
    ap.add_argument("--long-max-new-tokens", type=int, default=640)
    ap.add_argument("--samples-per-problem", type=int, default=2)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path("data/warmup"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-top-layers", type=int, default=8,
                    help="train only the top N transformer layers (of 24); omit-equivalent: 24")
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out = a.out or Path(f"checkpoints/warmup-{a.source}")
    device = pick_device(a.device)
    print(f"model {a.model} on {device}")

    rows = build_data(a, device)
    if a.keep == "correct":
        # in the worked format a wrong value becomes a visibly false equation
        # ("6 + 19 = 8"); training on those would teach that wrong arithmetic is fine
        rows = [r for r in rows if fully_correct(r)]
    n_long = 0
    if a.long_from is not None:
        long_rows = build_long(a, device)
        n_long = len(long_rows)
        rows = rows + long_rows
    n = len(rows)
    acc = sum(r["answer_correct"] for r in rows) / n
    step_acc = sum(r["step_acc"] for r in rows) / n
    print(f"{n} examples ({n_long} long); answers correct {acc:.2f}, steps correct {step_acc:.2f} "
          f"({'own solutions, ' + a.keep if a.source == 'self' else 'all correct'})")

    log, secs = train(a, rows, device)
    meta = {"base_model": a.model, "source": a.source, "keep": a.keep, "n_examples": n, "n_long": n_long,
            "long_from": str(a.long_from) if a.long_from else None, "data_answer_acc": acc,
            "data_step_acc": step_acc, "epochs": a.epochs, "lr": a.lr,
            "batch": a.micro_batch * a.grad_accum, "train_top_layers": a.train_top_layers, "train_seconds": round(secs), "loss": log}
    (a.out / "warmup_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {a.out} ({secs:.0f}s training)")


if __name__ == "__main__":
    main()
