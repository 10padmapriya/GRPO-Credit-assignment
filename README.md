# GRPO credit assignment: task generator and step verifiers

Phase 1 ("Build") of the DS-GA 1011 project plan. This is plain Python with no model or LLM judge.

```
grpo_credit/
  tasks.py     problem generator (chains of add / sub / mul, optional one hard "mod" step)
  verifier.py  parser, absolute + conditional step checks, four step labels
  rewards.py   reward variants R0-R4, outcome/step mixing, TRL reward function
  inject.py    error injection and recovery scoring (E4, E5)
scripts/build_dataset.py   writes train / test / held-out JSONL splits
tests/                     unit tests (pytest)
```

## Quick start

```bash
python -m pytest -q
python scripts/build_dataset.py --n-steps 8 --hard-op mod --hard-pos early --heldout-steps 6
```

## Generator knobs (`TaskConfig`)

| Knob | Values | Experiment |
|---|---|---|
| `n_steps` | 4, 8 (6 held out) | E3 length |
| `hard_op` | `None` or `"mod"` (exactly one hard step) | E1 |
| `hard_pos` | `"early"` (step 2), `"late"` (last step) or an index | E1 |
| `max_operand` | operand size; tune it so the base model solves about 10% or 50% | E2 |

The prompt always lists the start value and every operation, so any state can be recomputed (needed for recovery).
Each `mod` step is non-trivial: the value before it is at least twice the modulus.
Train and test splits never share a problem (`exclude=`).

## Step labels

| Absolute (= true state) | Conditional (= op applied to the model's own previous value) | Label |
|---|---|---|
| pass | pass | correct |
| fail | fail | new_error (also missing or unparseable steps) |
| fail | pass | propagated |
| pass | fail | recovery |

A wrong step followed by a valid operation can land back on the true path, for example through `mod`. That step is labelled `correct` and flagged `rejoined`.
`VerifyResult.right_answer_wrong_step` flags correct answers reached through a wrong step.

## Parsing

The parser reads `Step k: ...` lines and the last `Answer: ...` line.
In lenient mode (the default) it takes the last integer on the line, so `Step 2: 21 + 12 = 33` reads as 33. Strict mode (`strict=True`) requires either a bare number or the working form `<a> <op> <b> = <result>`.
If a step index appears twice, the first line wins. `Parsed.spans` gives each step's character span, which per-token advantages need.

## Rewards

`RewardConfig(variant="R2", outcome_weight=0.5)`. All variants except R0 use:

    total = w * outcome + (1 - w) * mean(step scores)

`make_trl_reward_fn(cfg)` plugs into `trl.GRPOTrainer` as a sequence-level reward. It reads the dataset's `problem_json` column.
Per-step (per-token) advantages need a custom trainer step: use `reward(...).steps` with `Parsed.spans`. That is phase 2.

## Base success rate (`scripts/base_rate.py`)

This script samples G solutions per problem from the untrained model and verifies each one. It reports:

- answer accuracy and pass@G
- step accuracy at each position, and on hard steps vs easy steps
- the share of each step label
- **format-ok**: the share of samples with every step line and an Answer line
- **acc|format**: answer accuracy among well-formatted samples
- the **informative-group rate** for each reward variant: the share of GRPO groups whose rewards are not all equal. A group with equal rewards gives zero gradient.

It then suggests the operand size closest to 10% and to 50% base accuracy.

```bash
python scripts/base_rate.py --n-steps 4 8 --operands 5 10 20 50 --n-problems 48 --samples 4
```

Sampling uses the model's own generation config (Qwen2.5-Instruct: top-p 0.8, top-k 20) at temperature 0.7. Set the GRPO trainer to the same values.
Prompts include a three-step worked example (`Problem.prompt(example=True)`) and ask for one line per step in the form `Step k: <previous result> <operation> <number> = <result>`, e.g. `Step 2: 8 * 3 = 24`.
Showing the working matters: with a bare `Step k: <number>` format the model has no scratch space, and a warm-up on that format cut 4-step accuracy from about 25% to 2%.

## Format warm-up (`scripts/sft_warmup.py`)

A short supervised fine-tune so the model writes the worked step format reliably before GRPO. Every reward variant starts from this checkpoint.

```bash
python scripts/sft_warmup.py --source self --epochs 3 --out checkpoints/warmup-self
python scripts/base_rate.py --model checkpoints/warmup-self --n-steps 2 3 4 8 --operands 10 20
```

- `--source self` (the default) samples the base model and reads its free-form answers with the lenient `parse_blocks`, which takes the result under each step heading. It rewrites them in the worked format (`tasks.render_worked`).
- `--keep correct` (the default) keeps only fully correct solutions, i.e. rejection-sampling SFT on the model's own outputs. With `--keep all`, wrong values become visibly false equations (`6 + 19 = 8`), which would teach that wrong arithmetic is acceptable.
- `--source reference` trains on the generator's correct solutions instead.
- The warm-up problems mix 2, 3, 4 and 8 steps, never the held-out 6.
- Only the top 8 of 24 layers are trained by default (`--train-top-layers`); a full fp32 fine-tune swaps on a 16 GB Mac.
- Training is a full fine-tune with loss on completion tokens only. Embeddings are frozen and gradient checkpointing is non-reentrant. A check stops the run if the transformer layers get no gradient.

## Results so far (Qwen2.5-0.5B-Instruct, 48 problems x 4 samples, temperature 0.7)

`results/*/summary.csv` (per-sample files are not committed). `base_rate_*` used the old bare-number prompt; everything else uses the worked format.

| setting | base, worked prompt | warmed | warmed informative R0 / R2 |
|---|---|---|---|
| 2-3 steps | 0.28-0.56 | 0.97-1.00 | 0.00-0.02 / 0.00-0.02 |
| 4 steps | 0.52-0.60 | 0.93-1.00 | 0.00-0.04 / 0.00-0.04 |
| 8 steps | 0.45-0.55 | 0.64-0.80 | 0.19-0.21 / 0.19-0.25 |
| 8 steps, early mod | 0.20-0.24 | 0.52-0.62 | 0.15-0.19 / 0.19-0.23 |

Takeaways: the worked format, not the warm-up, is what makes the model accurate; settings up to 8 steps are too easy for the warmed model (few informative groups), so E2 needs longer chains or larger operands (sweep in progress).
