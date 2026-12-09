# Improving credit assignment in long-horizon GRPO reasoning

DS-GA 1011 (NYU, Fall 2026) final project. Nikitha Rajendran, Padmapriya Venkatesh, Kalyaan Rao.

GRPO normally gives every token of an answer the same reward: whether the final answer was right.
On long step-by-step problems, that rewards bad steps inside lucky answers and punishes good steps
inside unlucky ones. We check every step and give each step's tokens their own credit, then ask:

- **H1** Does step-level credit learn faster or better than final-answer-only GRPO?
- **H2** Does it help most on the hard step?
- **H3** Does it change what the model does after a mistake: carry it on, or get back on track?

Everything runs on one 16 GB Mac (Apple MPS) with Qwen2.5-0.5B-Instruct.

## Task

Synthetic arithmetic chains where the true value after every step is known. Main setting: 8 steps,
operands up to 20, one hard `mod` step early (step 2). Example prompt and correct answer:

    Start with 6.
    Step 1: multiply by 3.
    Step 2: take the remainder when divided by 5.
    ...
    Step 8: subtract 14.
    ... This problem has 8 steps. After Step 8, write the Answer line.

    Step 1: 6 * 3 = 18
    Step 2: 18 mod 5 = 3
    ...
    Step 8: 27 - 14 = 13
    Answer: 13

## Rewards

Each step is checked two ways:

| Absolute (= true value) | Conditional (= op applied to the model's own previous value) | Label |
|---|---|---|
| pass | pass | correct |
| fail | fail | new_error |
| fail | pass | propagated (carried the earlier mistake on correctly) |
| pass | fail | recovery |

| Variant | Credit | Run here |
|---|---|---|
| R0 | final answer only (plain GRPO) | yes |
| R1 | steps before the first wrong one | no |
| R2 | each step that has the true value (absolute) | yes |
| R3 | each step that follows from the model's own previous value (conditional) | yes |
| R4 | R2 plus a bonus for recovery steps | no |

For R2-R4, a token in step k gets `w * a_outcome + (1 - w) * a_step_k` with `w = 0.5`. Both
advantages are normalised within the group of answers to the same problem. Tokens outside any step
line get `w * a_outcome`. Answers that never write an Answer line get zero for every step.

## Results (100 GRPO updates per reward, 1 seed each)

Test set: 200 held-out problems, greedy decoding, never seen in warm-up or training.
Figures are in `figures/` (made by `scripts/make_figures.py`).

| | before GRPO | R0 | R2 | R3 |
|---|---|---|---|---|
| Final-answer accuracy | 51.5% | 63.0% | **68.0%** | 66.0% |
| Hard step (mod) correct | 69.0% | 75.5% | 75.0% | 74.0% |
| Easy steps correct | 66.6% | 74.4% | 75.9% | 74.7% |
| Steps with a new mistake | 11.6% | 8.7% | 7.6% | **5.7%** |
| Steps carrying a mistake on | 21.4% | 16.7% | 16.7% | 19.7% |

**Recovery test** (`scripts/recovery_test.py`): a wrong value is planted at step 1, 4 or 7, and
the model continues from there.

| Carried the planted mistake to the end | before GRPO | R0 | R2 | R3 |
|---|---|---|---|---|
| planted at step 1 | 32% | 40.5% | 42.5% | **50%** |
| planted at step 4 | 69% | 76% | 78% | **85.5%** |
| planted at step 7 | 94.5% | 96% | 95.5% | 96.5% |

No model genuinely corrects a planted mistake: 0% at step 7, at most 2.5% at step 4, and the few
"corrections" are mostly miscopied operations. About 12% of step-1 cases land back on the true
value by chance, because the `mod` at step 2 can map the wrong and true values to the same number.

**What it means**

- **H1:** all three rewards improve accuracy by 11-16 points. R2 and R3 end 3-5 points above R0,
  but one standard error is about 3.4 points and there is one seed per reward, so this is a trend,
  not a significant result.
- **H2:** not supported at this scale. The hard step improves by about the same amount under every reward.
- **H3:** training makes the model more consistent, not more self-correcting. R3, which pays for
  correct arithmetic on a wrong value, carries mistakes on the most. Recovery would need to be
  trained directly (the E5 experiment, not run).

## Code

```
grpo_credit/
  tasks.py      problem generator and prompt
  verifier.py   parser, absolute + conditional step checks, step labels
  rewards.py    reward variants R0-R4
  credit.py     group-normalised advantages and per-token credit
  inject.py     planting a wrong step and scoring the continuation
  stats.py      summaries (accuracy by step, label shares, useful-group rate)
  warmup.py     warm-up problem sets
  hf.py         Hugging Face sampling helper
scripts/
  build_dataset.py   train / test / held-out JSONL splits
  base_rate.py       sample a model; measure accuracy, finish rate, useful groups
  sft_warmup.py      format warm-up (supervised, on the model's own correct answers)
  train_grpo.py      GRPO training loop with per-token credit
  recovery_test.py   E4 recovery test
  make_figures.py    report figures
tests/               unit tests (pytest)
results/             summaries of the sampling, warm-up and recovery experiments
runs/                config.json and log.jsonl for each training run
figures/             report figures (PNG and PDF)
```

Model weights (`checkpoints/`, `runs/*/model/`) and per-sample files are not committed.

## Reproduce

```bash
pip install -e ".[dev,train]" matplotlib
python -m pytest -q

# 1. format warm-up
python scripts/sft_warmup.py --source self --epochs 3 --out checkpoints/warmup-self

# 2. GRPO, one run per reward (about 80 min each on a 16 GB Mac)
python scripts/train_grpo.py --reward R0 --lr 3e-6 --updates 100 --eval-every 20 --eval-n 200 --out runs/main_r0
python scripts/train_grpo.py --reward R2 --lr 3e-6 --updates 100 --eval-every 20 --eval-n 200 --out runs/main_r2
python scripts/train_grpo.py --reward R3 --lr 3e-6 --updates 100 --eval-every 20 --eval-n 200 --out runs/main_r3

# 3. recovery test (about 15 min) and figures
python scripts/recovery_test.py --models base=checkpoints/warmup-self \
  R0=runs/main_r0/model R2=runs/main_r2/model R3=runs/main_r3/model --out results/recovery
python scripts/make_figures.py
```

## Training details

- Custom loop, not TRL: step credit needs a different advantage on each step's tokens.
- Each update: 8 problems x 8 sampled answers, at temperature 1.0 with no top-k, top-p or
  repetition penalty, so the policy is the model's own distribution. This roughly doubled the share
  of groups with a learning signal compared with the model's default sampling settings
  (`results/sampling_*`).
- Loss `-sum(credit * log p(token)) / tokens`, one AdamW step per batch. Training is on-policy, so
  the GRPO ratio is 1 and clipping does nothing. No KL penalty and no reference model, to fit in memory.
- fp32, top 8 of 24 layers trained (119M parameters), embeddings frozen, gradient checkpointing,
  gradient clipping at 1.0, learning rate 3e-6.
- Warm-up: a short supervised fine-tune on the base model's own correct answers, rewritten as
  `Step k: a op b = result` lines. Telling the model the number of steps raised the share of
  finished answers to 94-100% (`results/stopfix_*`).

## Parsing

The parser reads `Step k: ...` lines and the last `Answer: ...` line. By default it takes the last
integer on a step line, so `Step 2: 21 + 12 = 33` reads as 33. If a step number appears twice, the
first line wins. Step lines numbered above the problem's step count are counted as extra steps.
`Parsed.spans` gives each step's character span, which the per-token credit uses.
