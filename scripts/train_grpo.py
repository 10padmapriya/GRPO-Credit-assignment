"""GRPO training with outcome-only (R0) or step-level (R2, R3, R4) credit.

A small loop of our own instead of TRL, because step credit needs a different
advantage on each step's tokens. Each update:

  1. sample --problems problems from the training pool, write --group answers each
     (temperature 1.0, no top-k / top-p / repetition penalty: the policy as it is)
  2. check every answer, turn rewards into per-token credit (grpo_credit.credit)
  3. update with either paper-aligned clipped GRPO or the original one-step legacy loss

The default ``grpo`` path keeps rollout-policy log-probabilities fixed, performs
multiple policy epochs with the clipped surrogate, and optionally applies the
DeepSeekMath reference-policy KL estimator. ``legacy`` reproduces the original
one-step group-relative REINFORCE implementation.

Example:
    python scripts/train_grpo.py --reward R2 --updates 100 --out runs/r2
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

from grpo_credit import RewardConfig, TaskConfig, generate_dataset, problem_key, verify  # noqa: E402
from grpo_credit.credit import group_credit, token_char_spans, token_credit  # noqa: E402
from grpo_credit.hf import pick_device  # noqa: E402
from grpo_credit.inject import injected_prefix, injection_point, wrong_value  # noqa: E402
from grpo_credit.objective import clipped_surrogate, positive_reference_kl  # noqa: E402
from grpo_credit.reproducibility import manifest, split_manifest  # noqa: E402
from grpo_credit.stats import informative, summarize  # noqa: E402
from grpo_credit.warmup import LONG_OPERANDS, LONG_STEPS, warmup_problems  # noqa: E402


def warmup_keys() -> set:
    """Every problem the warm-up could have seen (sft_warmup.py, default seed 0)."""
    ps = warmup_problems(2000, seed=50_000) + warmup_problems(
        1000, seed=70_000, steps=LONG_STEPS, operands=LONG_OPERANDS)
    return {problem_key(p) for p in ps}


def recovery_prefixes(problems, fraction: float, points: list[str], seed: int) -> list[dict]:
    """Deterministically choose planted-error prefixes for an E5 training batch."""
    rng = random.Random(seed)
    rows = []
    for problem in problems:
        if rng.random() >= fraction:
            rows.append({"prefix": "", "point": None, "k": None, "wrong": None})
            continue
        point = rng.choice(points)
        k = injection_point(problem, point)
        wrong = wrong_value(problem.states[k], rng)
        rows.append({
            "prefix": injected_prefix(problem, k, wrong),
            "point": point,
            "k": k,
            "wrong": wrong,
        })
    return rows


def continuation_step_spans(spans, prefix_length: int):
    """Translate full-solution character spans to generated-continuation coordinates."""
    return [
        None if span is None or span[1] <= prefix_length
        else (max(0, span[0] - prefix_length), span[1] - prefix_length)
        for span in spans
    ]


class Policy:
    def __init__(self, a, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device, self.a = torch, device, a
        self.forward_micro_batch = 1 if device == "mps" else a.micro_batch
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
        self.ref = None
        if a.algorithm == "grpo" and a.kl_beta > 0:
            ref_path = a.ref_model or a.model
            ref_dtype = getattr(torch, a.ref_dtype)
            self.ref = AutoModelForCausalLM.from_pretrained(ref_path, dtype=ref_dtype).to(device).eval()
            self.ref.requires_grad_(False)
        self.eos = set(m.generation_config.eos_token_id if isinstance(m.generation_config.eos_token_id, list)
                       else [m.generation_config.eos_token_id]) | {self.tok.eos_token_id}
        self.pad = self.tok.pad_token_id
        print(f"trainable params {sum(p.numel() for p in self.params) / 1e6:.0f}M", flush=True)
        if device == "mps" and a.micro_batch != 1:
            print("MPS stability: overriding forward micro-batch to 1", flush=True)

    def chat(self, text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)

    def _generate_encoded(self, enc, n, sample: bool, seed: int):
        torch = self.torch
        torch.manual_seed(seed)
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

    def generate_inputs(self, rendered_inputs, n, sample: bool, seed: int):
        """Returns (prompt ids, prompt mask, completion ids [B*n, T], completion mask)."""
        enc = self.tok(rendered_inputs, return_tensors="pt", padding=True).to(self.device)
        return self._generate_encoded(enc, n, sample, seed)

    def generate(self, prompts, n, sample: bool, seed: int):
        return self.generate_inputs([self.chat(p) for p in prompts], n, sample, seed)

    def generate_grouped_inputs(self, rendered_inputs, n, sample: bool, seed: int):
        """Generate in small prompt chunks, then repad rollouts into one training batch.

        Small chunks avoid an MPS multinomial failure observed when a reference model
        and many return sequences share the device. Seeds remain deterministic.
        """
        torch = self.torch
        chunk_size = self.a.generation_batch
        # Pad once before chunking. Post-hoc prompt padding changes the exact
        # physical context used during generation and produced non-finite MPS
        # log-probabilities when the same rollouts were scored.
        encoded = self.tok(rendered_inputs, return_tensors="pt", padding=True)
        batches = []
        for start in range(0, len(rendered_inputs), chunk_size):
            enc = {
                key: value[start:start + chunk_size].to(self.device)
                for key, value in encoded.items()
            }
            batches.append(self._generate_encoded(enc, n, sample, seed + start))
        max_completion = max(batch[2].shape[1] for batch in batches)
        prompt_ids, prompt_masks, completions, completion_masks = [], [], [], []
        for p_ids, p_mask, comp, mask in batches:
            right = max_completion - comp.shape[1]
            prompt_ids.append(p_ids)
            prompt_masks.append(p_mask)
            completions.append(torch.nn.functional.pad(comp, (0, right), value=self.pad))
            completion_masks.append(torch.nn.functional.pad(mask, (0, right), value=0))
        return (
            torch.cat(prompt_ids),
            torch.cat(prompt_masks),
            torch.cat(completions),
            torch.cat(completion_masks),
        )

    def texts(self, comp, mask):
        out = []
        for i in range(comp.shape[0]):
            ids = comp[i][mask[i].bool()].tolist()
            pieces = [self.tok.decode([t], skip_special_tokens=True) for t in ids]
            out.append(("".join(pieces), pieces))
        return out

    def _logps(self, model, p_ids, p_mask, comp, mask, require_grad: bool):
        """Completion-token log probabilities, returned on the CPU."""
        torch = self.torch
        B, P = p_ids.shape
        mb = self.forward_micro_batch
        pieces = []
        context = torch.enable_grad() if require_grad else torch.no_grad()
        with context:
            for s in range(0, B, mb):
                ids = torch.cat([p_ids[s:s + mb], comp[s:s + mb]], 1).to(self.device)
                att = torch.cat([p_mask[s:s + mb], mask[s:s + mb]], 1).to(self.device)
                pos = (att.cumsum(1) - 1).clamp(min=0)
                h = model.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
                h = h[:, P - 1:-1]
                logits = model.lm_head(h).float()
                logp = torch.log_softmax(logits, -1).gather(
                    -1, comp[s:s + mb].to(self.device)[..., None]
                )[..., 0]
                valid = mask[s:s + mb].to(self.device).bool()
                if not torch.isfinite(logp[valid]).all():
                    raise FloatingPointError("non-finite log probability on a generated token")
                logp = torch.where(valid, logp, torch.zeros_like(logp))
                pieces.append(logp if require_grad else logp.cpu())
        return torch.cat(pieces, 0)

    def rollout_logps(self, p_ids, p_mask, comp, mask):
        self.model.eval()
        self.model.config.use_cache = False
        old = self._logps(self.model, p_ids, p_mask, comp, mask, require_grad=False)
        ref = None
        if self.ref is not None:
            self.ref.config.use_cache = False
            ref = self._logps(self.ref, p_ids, p_mask, comp, mask, require_grad=False)
        return old, ref

    def step_rollout_groups(self, groups):
        """One update over ragged prompt groups without post-generation prompt padding."""
        torch = self.torch
        self.model.train()
        self.model.config.use_cache = False
        n_tok = sum(group["mask"].sum().item() for group in groups)
        total_b = sum(group["p_ids"].shape[0] for group in groups)
        mb = self.forward_micro_batch
        epochs = self.a.policy_epochs if self.a.algorithm == "grpo" else 1
        losses, grad_norms, clip_n, kl_sum = [], [], 0.0, 0.0
        for _ in range(epochs):
            self.opt.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            for group in groups:
                p_ids, p_mask = group["p_ids"], group["p_mask"]
                comp, mask, adv = group["comp"], group["mask"], group["adv"]
                old_logp, ref_logp = group["old_logp"], group["ref_logp"]
                B, P = p_ids.shape
                for s in range(0, B, mb):
                    ids = torch.cat([p_ids[s:s + mb], comp[s:s + mb]], 1).to(self.device)
                    att = torch.cat([p_mask[s:s + mb], mask[s:s + mb]], 1).to(self.device)
                    pos = (att.cumsum(1) - 1).clamp(min=0)
                    h = self.model.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
                    h = h[:, P - 1:-1]
                    logits = self.model.lm_head(h).float()
                    logp = torch.log_softmax(logits, -1).gather(
                        -1, comp[s:s + mb].to(self.device)[..., None]
                    )[..., 0]
                    m = mask[s:s + mb].to(self.device).float()
                    valid = m.bool()
                    if not torch.isfinite(logp[valid]).all():
                        raise FloatingPointError(
                            "non-finite policy log probability on a generated token"
                        )
                    logp = torch.where(valid, logp, torch.zeros_like(logp))
                    advantages = adv[s:s + mb].to(self.device)
                    if self.a.algorithm == "legacy":
                        loss = -(advantages * logp * m).sum() / n_tok
                    else:
                        # DeepSeekMath averages tokens within each completion, then
                        # averages completions, rather than weighting long answers more.
                        lengths = mask[s:s + mb].sum(1).clamp(min=1).to(self.device).float()
                        objective_weight = m / lengths[:, None] / total_b
                        old = old_logp[s:s + mb].to(self.device)
                        ratio = torch.exp(logp - old)
                        surrogate = clipped_surrogate(
                            ratio, advantages, self.a.clip_eps, torch.minimum,
                        )
                        loss = -(surrogate * objective_weight).sum()
                        clip_n += (((ratio - 1).abs() > self.a.clip_eps) * m).sum().item()
                        if ref_logp is not None and self.a.kl_beta > 0:
                            per_token_kl = positive_reference_kl(
                                logp, ref_logp[s:s + mb].to(self.device), torch.exp,
                            )
                            loss = loss + self.a.kl_beta * (per_token_kl * objective_weight).sum()
                            kl_sum += (per_token_kl.detach() * m).sum().item()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            "non-finite GRPO loss; no optimizer step was applied"
                        )
                    loss.backward()
                    epoch_loss += loss.item()
                    del h, logits, logp, loss
            gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0).item()
            if not math.isfinite(gn):
                self.opt.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    "non-finite gradient norm; no optimizer step was applied"
                )
            self.opt.step()
            losses.append(epoch_loss)
            grad_norms.append(gn)
        if self.device == "mps":
            torch.mps.empty_cache()
        denom = n_tok * epochs
        return {
            "loss": sum(losses) / len(losses),
            "grad_norm": max(grad_norms),
            "clip_fraction": clip_n / denom if self.a.algorithm == "grpo" else 0.0,
            "reference_kl": kl_sum / denom if ref_logp is not None else 0.0,
        }

    def step(self, p_ids, p_mask, comp, mask, adv, old_logp=None, ref_logp=None):
        """Compatibility wrapper for a single rectangular rollout batch."""
        return self.step_rollout_groups([{
            "p_ids": p_ids,
            "p_mask": p_mask,
            "comp": comp,
            "mask": mask,
            "adv": adv,
            "old_logp": old_logp,
            "ref_logp": ref_logp,
        }])

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.tok.save_pretrained(path)
        sd = {k: v.to("cpu", self.torch.bfloat16) for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(path, state_dict=sd)


def evaluate(pol: Policy, probs, bs: int):
    groups = []
    predictions = []
    for i in range(0, len(probs), bs):
        chunk = probs[i:i + bs]
        _, _, comp, mask = pol.generate([p.prompt() for p in chunk], 1, sample=False, seed=0)
        for p, (t, _) in zip(chunk, pol.texts(comp, mask)):
            result = verify(p, t)
            groups.append([result])
            predictions.append({
                "problem_id": p.id,
                "gold_answer": p.answer,
                "problem_json": p.to_json(),
                "completion": t,
                **result.to_dict(),
            })
    st = summarize(probs, groups, variants=("R0",))
    flat = [g[0] for g in groups]
    metrics = {
        "acc": st.answer_acc,
        "finished": sum(r.finished for r in flat) / len(flat),
        "hard_step_acc": st.hard_step_acc,
        "easy_step_acc": st.easy_step_acc,
        "all_steps_correct": st.all_steps_correct,
        "all_equations_correct": st.all_equations_correct,
        "full_equation_acc": st.full_equation_acc,
        "equation_parse_rate": st.equation_parse_rate,
        "equation_arithmetic_acc": st.equation_arithmetic_acc,
        "equation_operation_acc": st.equation_operation_acc,
        "equation_chain_acc": st.equation_chain_acc,
        "verified_correction_rate": st.verified_correction_rate,
        "off_path_new_error_rate": st.off_path_new_error_rate,
        **{f"label_{k}": v for k, v in st.label_shares.items()},
        "step_acc_by_pos": st.step_acc_by_pos,
    }
    return metrics, predictions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward", default="R0", choices=["R0", "R1", "R2", "R3", "R4"])
    ap.add_argument("--outcome-weight", type=float, default=0.5)
    ap.add_argument("--recovery-bonus", type=float, default=0.5)
    ap.add_argument("--injection-fraction", type=float, default=0.0,
                    help="fraction of training problems prefixed with a planted wrong step")
    ap.add_argument("--injection-points", nargs="+", choices=["early", "middle", "late"],
                    default=["early", "middle", "late"])
    ap.add_argument("--credit-assignment", choices=["local", "scalar"], default="local",
                    help="step-local credit or scalar-reward broadcast ablation")
    ap.add_argument("--algorithm", choices=["grpo", "legacy"], default="grpo")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--policy-epochs", type=int, default=2)
    ap.add_argument("--kl-beta", type=float, default=0.04,
                    help="reference-policy KL weight; set 0 to disable the reference model")
    ap.add_argument("--ref-model", default=None, help="fixed reference checkpoint; defaults to --model")
    ap.add_argument("--ref-dtype", choices=["float32", "bfloat16"], default="float32",
                    help="float32 is the stable default on Apple MPS")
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
    ap.add_argument("--generation-batch", type=int, default=1,
                    help="prompts per sampled generation call; 1 is stable on Apple MPS")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=128)
    ap.add_argument("--test-n", type=int, default=200,
                    help="untouched final-test size; evaluated only after training")
    ap.add_argument("--challenge-n", type=int, default=200,
                    help="once-only held-out-length challenge size; 0 disables it")
    ap.add_argument("--challenge-steps", type=int, default=12)
    ap.add_argument("--dev-seed", type=int, default=424_242)
    ap.add_argument("--test-seed", type=int, default=515_151)
    ap.add_argument("--challenge-seed", type=int, default=626_262)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.policy_epochs < 1:
        ap.error("--policy-epochs must be at least 1")
    if a.generation_batch < 1:
        ap.error("--generation-batch must be at least 1")
    if a.eval_n < 1 or a.test_n < 1 or a.challenge_n < 0:
        ap.error("--eval-n and --test-n must be positive; --challenge-n cannot be negative")
    if a.kl_beta < 0:
        ap.error("--kl-beta cannot be negative")
    if not 0 <= a.injection_fraction <= 1:
        ap.error("--injection-fraction must be in [0, 1]")
    if a.injection_fraction and a.reward != "R4":
        ap.error("injected recovery training currently requires --reward R4")

    random.seed(a.seed)
    device = pick_device(a.device)
    hard = None if a.hard_op == "none" else a.hard_op
    hard_pos = int(a.hard_pos) if a.hard_pos.isdigit() else a.hard_pos
    task = TaskConfig(n_steps=a.n_steps, hard_op=hard, hard_pos=hard_pos, max_operand=a.max_operand)
    excl = warmup_keys()
    # Development is inspected during training; final test is evaluated once at the end.
    eval_set = generate_dataset(
        task, a.eval_n, seed=a.dev_seed, prefix=f"{task.tag()}-dev", exclude=excl,
    )
    excl |= {problem_key(p) for p in eval_set}
    test_set = generate_dataset(
        task, a.test_n, seed=a.test_seed, prefix=f"{task.tag()}-test", exclude=excl,
    )
    excl |= {problem_key(p) for p in test_set}
    challenge_set = []
    challenge_task = None
    if a.challenge_n:
        challenge_hard_pos = hard_pos
        if isinstance(challenge_hard_pos, int) and challenge_hard_pos > a.challenge_steps:
            ap.error("--hard-pos exceeds --challenge-steps")
        challenge_task = TaskConfig(
            n_steps=a.challenge_steps,
            hard_op=hard,
            hard_pos=challenge_hard_pos,
            max_operand=a.max_operand,
        )
        challenge_set = generate_dataset(
            challenge_task,
            a.challenge_n,
            seed=a.challenge_seed,
            prefix=f"{challenge_task.tag()}-challenge",
            exclude=excl,
        )
        excl |= {problem_key(p) for p in challenge_set}
    pool = generate_dataset(task, a.updates * a.problems, seed=1_000 + a.seed, prefix=f"{task.tag()}-train",
                            exclude=excl)
    cfg = RewardConfig(
        a.reward,
        outcome_weight=a.outcome_weight,
        recovery_bonus=a.recovery_bonus,
    )

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**vars(a), "out": str(a.out), "task": task.tag(),
                                                   "device": device}, indent=1))
    repo = Path(__file__).resolve().parents[1]
    (a.out / "manifest.json").write_text(json.dumps(manifest(repo), indent=2) + "\n")
    split_specs = {
        "dev": (a.dev_seed, eval_set),
        "test": (a.test_seed, test_set),
        "train": (1_000 + a.seed, pool),
    }
    if challenge_set:
        split_specs["challenge"] = (a.challenge_seed, challenge_set)
    splits = split_manifest(
        task.tag(),
        split_specs,
    )
    splits["challenge_task"] = challenge_task.tag() if challenge_task is not None else None
    (a.out / "split_manifest.json").write_text(json.dumps(splits, indent=2) + "\n")
    pol = Policy(a, device)
    flog = (a.out / "log.jsonl").open("w")
    fsamp = (a.out / "samples.jsonl").open("w")
    fpred = (a.out / "eval_predictions.jsonl").open("w")
    t_start = time.time()

    def do_eval(u, probs, split):
        t = time.time()
        ev, predictions = evaluate(pol, probs, a.eval_batch)
        rec = {
            "type": "eval", "split": split, "update": u, **ev,
            "seconds": round(time.time() - t, 1),
        }
        flog.write(json.dumps(rec) + "\n")
        flog.flush()
        for prediction in predictions:
            fpred.write(json.dumps({"split": split, "update": u, **prediction}) + "\n")
        fpred.flush()
        hs = ev["hard_step_acc"]
        print(f"[{split} u{u}] acc {ev['acc']:.3f} finished {ev['finished']:.3f} "
              f"hard {hs if hs is None else round(hs, 3)} ({rec['seconds']}s)", flush=True)

    do_eval(0, eval_set, "dev")
    for u in range(1, a.updates + 1):
        t0 = time.time()
        probs = pool[(u - 1) * a.problems:u * a.problems]
        injection_rows = recovery_prefixes(
            probs,
            a.injection_fraction,
            a.injection_points,
            seed=a.seed * 100_003 + u,
        )
        rendered_inputs = [
            pol.chat(problem.prompt()) + row["prefix"]
            for problem, row in zip(probs, injection_rows)
        ]
        rollout_groups, texts_by_group = [], []
        if device == "mps":
            # Keep each prompt in its exact generation context; post-hoc padding
            # causes non-finite Qwen log-probabilities on MPS.
            for gi, rendered in enumerate(rendered_inputs):
                p_ids, p_mask, comp, mask = pol.generate_inputs(
                    [rendered],
                    a.group,
                    sample=True,
                    seed=a.seed * 100_003 + u + gi,
                )
                rollout_groups.append({
                    "p_ids": p_ids,
                    "p_mask": p_mask,
                    "comp": comp,
                    "mask": mask,
                })
                texts_by_group.append(pol.texts(comp, mask))
        else:
            p_ids, p_mask, comp, mask = pol.generate_grouped_inputs(
                rendered_inputs,
                a.group,
                sample=True,
                seed=a.seed * 100_003 + u,
            )
            for gi in range(len(probs)):
                sl = slice(gi * a.group, (gi + 1) * a.group)
                rollout_groups.append({
                    "p_ids": p_ids[sl],
                    "p_mask": p_mask[sl],
                    "comp": comp[sl],
                    "mask": mask[sl],
                })
                texts_by_group.append(pol.texts(comp[sl], mask[sl]))
        t_gen = time.time() - t0
        results, totals, useful, useful_active = [], [], 0, 0
        for gi, p in enumerate(probs):
            rollout = rollout_groups[gi]
            texts = texts_by_group[gi]
            adv = pol.torch.zeros(
                rollout["comp"].shape, dtype=pol.torch.float32,
            )
            prefix = injection_rows[gi]["prefix"]
            res = [verify(p, prefix + text[0]) for text in texts]
            results += res
            useful += informative([float(r.answer_correct) for r in res])
            credits = group_credit(res, cfg, assignment=a.credit_assignment)
            signatures = {(round(c.outside, 9), tuple(round(x, 9) for x in c.per_step)) for c in credits}
            useful_active += len(signatures) > 1
            for i, (r, c) in enumerate(zip(res, credits)):
                totals.append(c.total_reward)
                generated_spans = continuation_step_spans(r.parsed.spans, len(prefix))
                tc = token_credit(c, generated_spans, token_char_spans(texts[i][1]))
                adv[i, :len(tc)] = pol.torch.tensor(tc)
            old_logp, ref_logp = pol.rollout_logps(
                rollout["p_ids"], rollout["p_mask"], rollout["comp"], rollout["mask"],
            )
            rollout.update({
                "adv": adv,
                "old_logp": old_logp,
                "ref_logp": ref_logp,
            })
        update_stats = pol.step_rollout_groups(rollout_groups)
        labels = [lab.value for r in results for lab in r.labels]
        rec = {"type": "train", "update": u,
               "reward": sum(totals) / len(totals),
               "acc": sum(r.answer_correct for r in results) / len(results),
               "finished": sum(r.finished for r in results) / len(results),
               "useful_groups_R0": useful / len(probs),
               "useful_groups_active": useful_active / len(probs),
               "injected_groups": sum(bool(row["prefix"]) for row in injection_rows),
               "recovery_steps": labels.count("recovery"), "carried_steps": labels.count("propagated"),
               "tokens": sum(int(group["mask"].sum()) for group in rollout_groups),
               **update_stats,
               "gen_s": round(t_gen, 1), "total_s": round(time.time() - t0, 1)}
        flog.write(json.dumps(rec) + "\n")
        flog.flush()
        for i, (result, total_reward) in enumerate(zip(results, totals)):
            fsamp.write(json.dumps({
                "update": u,
                "group_index": i // a.group,
                "completion_index": i % a.group,
                "problem_json": probs[i // a.group].to_json(),
                "injection": injection_rows[i // a.group],
                "total_reward": total_reward,
                "completion": texts_by_group[i // a.group][i % a.group][0],
                **result.to_dict(),
            }) + "\n")
        fsamp.flush()
        print(f"u{u:>3} reward {rec['reward']:.3f} acc {rec['acc']:.3f} fin {rec['finished']:.2f} "
              f"useful {rec['useful_groups_R0']:.2f} gn {rec['grad_norm']:.2f} "
              f"clip {rec['clip_fraction']:.2f} ({rec['gen_s']}s gen, {rec['total_s']}s)",
              flush=True)
        if u % a.eval_every == 0 or u == a.updates:
            do_eval(u, eval_set, "dev")
        del rollout_groups, texts_by_group
        gc.collect()

    do_eval(a.updates, test_set, "test")
    if challenge_set:
        do_eval(a.updates, challenge_set, "challenge")
    pol.save(a.out / "model")
    print(f"done in {(time.time() - t_start) / 60:.1f} min; model in {a.out / 'model'}", flush=True)


if __name__ == "__main__":
    main()
