"""GRPO training with outcome-only (R0) or step-level (R2, R3, R4) credit.

A small loop of our own instead of TRL, because step credit needs a different
advantage on each step's tokens. Each update:

  1. sample --problems problems from the training pool, write --group answers each
     (temperature 1.0, no top-k / top-p / repetition penalty: the policy as it is)
  2. check every answer, turn rewards into per-token credit (grpo_credit.credit)
  3. one policy-gradient step: loss = -sum(credit * log p(token)) / tokens in the batch

On-policy with one step per batch, so the GRPO ratio is 1 and clipping does nothing;
no KL penalty and no reference model (saves memory on a 16 GB Mac).

Example:
    python scripts/train_grpo.py --reward R2 --updates 100 --out runs/r2
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit import RewardConfig, TaskConfig, generate_dataset, problem_key, verify  # noqa: E402
from grpo_credit.credit import group_credit, token_char_spans, token_credit  # noqa: E402
from grpo_credit.hf import pick_device  # noqa: E402
from grpo_credit.stats import informative, summarize  # noqa: E402
from grpo_credit.warmup import LONG_OPERANDS, LONG_STEPS, warmup_problems  # noqa: E402


def warmup_keys() -> set:
    """Every problem the warm-up could have seen (sft_warmup.py, default seed 0)."""
    ps = warmup_problems(2000, seed=50_000) + warmup_problems(
        1000, seed=70_000, steps=LONG_STEPS, operands=LONG_OPERANDS)
    return {problem_key(p) for p in ps}


class Policy:
    def __init__(self, a, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device, self.a = torch, device, a
        self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(device)
        m = self.model
        m.get_input_embeddings().weight.requires_grad_(False)  # tied to lm_head: frozen too
        layers = m.model.layers
        for layer in layers[:len(layers) - a.train_top_layers]:
            layer.requires_grad_(False)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.params = [p for p in m.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.eos = set(m.generation_config.eos_token_id if isinstance(m.generation_config.eos_token_id, list)
                       else [m.generation_config.eos_token_id]) | {self.tok.eos_token_id}
        self.pad = self.tok.pad_token_id
        print(f"trainable params {sum(p.numel() for p in self.params) / 1e6:.0f}M", flush=True)

    def chat(self, text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)

    def generate(self, prompts, n, sample: bool, seed: int):
        """Returns (prompt ids, prompt mask, completion ids [B*n, T], completion mask)."""
        torch = self.torch
        torch.manual_seed(seed)
        enc = self.tok([self.chat(p) for p in prompts], return_tensors="pt", padding=True).to(self.device)
        kw = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0) if sample else \
            dict(do_sample=False, temperature=None, top_k=None, top_p=None)
        self.model.eval()
        self.model.config.use_cache = True
        with torch.no_grad():
            out = self.model.generate(**enc, **kw, repetition_penalty=1.0, num_return_sequences=n,
                                      max_new_tokens=self.a.max_new_tokens, pad_token_id=self.pad)
        comp = out[:, enc["input_ids"].shape[1]:].cpu()
        mask = torch.zeros_like(comp)
        for i in range(comp.shape[0]):
            row = comp[i].tolist()
            end = next((j for j, t in enumerate(row) if t in self.eos), len(row) - 1)
            mask[i, :end + 1] = 1
        p_ids = enc["input_ids"].repeat_interleave(n, 0).cpu()
        p_mask = enc["attention_mask"].repeat_interleave(n, 0).cpu()
        return p_ids, p_mask, comp, mask

    def texts(self, comp, mask):
        out = []
        for i in range(comp.shape[0]):
            ids = comp[i][mask[i].bool()].tolist()
            pieces = [self.tok.decode([t], skip_special_tokens=True) for t in ids]
            out.append(("".join(pieces), pieces))
        return out

    def step(self, p_ids, p_mask, comp, mask, adv):
        """One optimizer step on credit-weighted log-probs. adv: [B, T] (0 where masked)."""
        torch = self.torch
        self.model.train()
        self.model.config.use_cache = False
        n_tok = mask.sum().item()
        B, P = p_ids.shape
        mb = self.a.micro_batch
        total_loss = 0.0
        for s in range(0, B, mb):
            ids = torch.cat([p_ids[s:s + mb], comp[s:s + mb]], 1).to(self.device)
            att = torch.cat([p_mask[s:s + mb], mask[s:s + mb]], 1).to(self.device)
            pos = (att.cumsum(1) - 1).clamp(min=0)  # left padding: positions as in generate()
            h = self.model.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
            h = h[:, P - 1:-1]  # states that predict each completion token
            logits = self.model.lm_head(h).float()
            logp = torch.log_softmax(logits, -1).gather(-1, comp[s:s + mb].to(self.device)[..., None])[..., 0]
            m = mask[s:s + mb].to(self.device).float()
            loss = -(adv[s:s + mb].to(self.device) * logp * m).sum() / n_tok
            loss.backward()
            total_loss += loss.item()
            del h, logits, logp, loss
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0).item()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.device == "mps":
            torch.mps.empty_cache()
        return total_loss, gn

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.tok.save_pretrained(path)
        sd = {k: v.to("cpu", self.torch.bfloat16) for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(path, state_dict=sd)


def evaluate(pol: Policy, probs, bs: int):
    groups = []
    for i in range(0, len(probs), bs):
        chunk = probs[i:i + bs]
        _, _, comp, mask = pol.generate([p.prompt() for p in chunk], 1, sample=False, seed=0)
        for p, (t, _) in zip(chunk, pol.texts(comp, mask)):
            groups.append([verify(p, t)])
    st = summarize(probs, groups, variants=("R0",))
    flat = [g[0] for g in groups]
    return {"acc": st.answer_acc, "finished": sum(r.finished for r in flat) / len(flat),
            "hard_step_acc": st.hard_step_acc, "easy_step_acc": st.easy_step_acc,
            "all_steps_correct": st.all_steps_correct, **{f"label_{k}": v for k, v in st.label_shares.items()},
            "step_acc_by_pos": st.step_acc_by_pos}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward", default="R0", choices=["R0", "R2", "R3", "R4"])
    ap.add_argument("--outcome-weight", type=float, default=0.5)
    ap.add_argument("--model", default="checkpoints/warmup-self")
    ap.add_argument("--n-steps", type=int, default=8)
    ap.add_argument("--hard-op", default="mod", help="'none' for all easy steps")
    ap.add_argument("--hard-pos", default="early")
    ap.add_argument("--max-operand", type=int, default=20)
    ap.add_argument("--problems", type=int, default=8, help="problems per update")
    ap.add_argument("--group", type=int, default=8, help="answers per problem")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--train-top-layers", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    random.seed(a.seed)
    device = pick_device(a.device)
    hard = None if a.hard_op == "none" else a.hard_op
    hard_pos = int(a.hard_pos) if a.hard_pos.isdigit() else a.hard_pos
    task = TaskConfig(n_steps=a.n_steps, hard_op=hard, hard_pos=hard_pos, max_operand=a.max_operand)
    excl = warmup_keys()
    # the eval set is fixed across runs and seeds; the training pool depends on --seed
    eval_set = generate_dataset(task, a.eval_n, seed=424_242, prefix=f"{task.tag()}-eval", exclude=excl)
    excl |= {problem_key(p) for p in eval_set}
    pool = generate_dataset(task, a.updates * a.problems, seed=1_000 + a.seed, prefix=f"{task.tag()}-train",
                            exclude=excl)
    cfg = RewardConfig(a.reward, outcome_weight=a.outcome_weight)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**vars(a), "out": str(a.out), "task": task.tag(),
                                                   "device": device}, indent=1))
    pol = Policy(a, device)
    flog = (a.out / "log.jsonl").open("a")
    fsamp = (a.out / "samples.jsonl").open("a")
    t_start = time.time()

    def do_eval(u):
        t = time.time()
        ev = evaluate(pol, eval_set, a.eval_batch)
        rec = {"type": "eval", "update": u, **ev, "seconds": round(time.time() - t, 1)}
        flog.write(json.dumps(rec) + "\n")
        flog.flush()
        hs = ev["hard_step_acc"]
        print(f"[eval u{u}] acc {ev['acc']:.3f} finished {ev['finished']:.3f} "
              f"hard {hs if hs is None else round(hs, 3)} ({rec['seconds']}s)", flush=True)

    do_eval(0)
    for u in range(1, a.updates + 1):
        t0 = time.time()
        probs = pool[(u - 1) * a.problems:u * a.problems]
        p_ids, p_mask, comp, mask = pol.generate([p.prompt() for p in probs], a.group, sample=True,
                                                 seed=a.seed * 100_003 + u)
        t_gen = time.time() - t0
        texts = pol.texts(comp, mask)
        adv = pol.torch.zeros(comp.shape, dtype=pol.torch.float32)
        results, totals, useful = [], [], 0
        for gi, p in enumerate(probs):
            idx = range(gi * a.group, (gi + 1) * a.group)
            res = [verify(p, texts[i][0]) for i in idx]
            results += res
            useful += informative([float(r.answer_correct) for r in res])
            for i, r, c in zip(idx, res, group_credit(res, cfg)):
                totals.append(c.total_reward)
                tc = token_credit(c, r.parsed.spans, token_char_spans(texts[i][1]))
                adv[i, :len(tc)] = pol.torch.tensor(tc)
        loss, gn = pol.step(p_ids, p_mask, comp, mask, adv)
        labels = [lab.value for r in results for lab in r.labels]
        rec = {"type": "train", "update": u,
               "reward": sum(totals) / len(totals),
               "acc": sum(r.answer_correct for r in results) / len(results),
               "finished": sum(r.finished for r in results) / len(results),
               "useful_groups_R0": useful / len(probs),
               "recovery_steps": labels.count("recovery"), "carried_steps": labels.count("propagated"),
               "tokens": int(mask.sum()), "loss": loss, "grad_norm": gn,
               "gen_s": round(t_gen, 1), "total_s": round(time.time() - t0, 1)}
        flog.write(json.dumps(rec) + "\n")
        flog.flush()
        for i in range(0, len(results), a.group):  # one answer per problem
            fsamp.write(json.dumps({"update": u, "completion": texts[i][0], **results[i].to_dict()}) + "\n")
        fsamp.flush()
        print(f"u{u:>3} reward {rec['reward']:.3f} acc {rec['acc']:.3f} fin {rec['finished']:.2f} "
              f"useful {rec['useful_groups_R0']:.2f} gn {gn:.2f} ({rec['gen_s']}s gen, {rec['total_s']}s)",
              flush=True)
        if u % a.eval_every == 0 or u == a.updates:
            do_eval(u)
        del p_ids, p_mask, comp, mask, adv
        gc.collect()

    pol.save(a.out / "model")
    print(f"done in {(time.time() - t_start) / 60:.1f} min; model in {a.out / 'model'}", flush=True)


if __name__ == "__main__":
    main()
