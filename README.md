# Improving credit assignment in long-horizon GRPO reasoning

DS-GA 1011 (NYU, Fall 2026) final project. Nikitha Rajendran, Padmapriya Venkatesh, Kalyaan Rao.

Outcome-only GRPO commonly gives every token in a sampled answer the same group-relative
final-answer advantage. On long step-by-step problems, that can reward bad steps inside lucky
answers and punish good steps inside unsuccessful ones. We check every step and give each step's
tokens their own credit, then ask:

- **H1** Does step-level credit learn faster or better than final-answer-only GRPO?
- **H2** Does it help most on the hard step?
- **H3** Does it change what the model does after a mistake: carry it on, or get back on track?

Everything runs on one 16 GB Mac (Apple MPS) with Qwen2.5-0.5B-Instruct.

The contribution is a controlled deterministic comparison of credit-assignment rules, not a new
process-GRPO algorithm. Arithmetic is the mechanistic testbed because it provides exact latent
states and controlled interventions. GSM8K is used separately for external validity; broad
mathematical-reasoning claims require improvement there and across independent training seeds.
Each confirmatory run also evaluates a frozen 12-step synthetic challenge set to test length
generalization beyond the eight-step training distribution.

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

## Exploratory results (legacy optimizer, 100 updates, 1 seed each)

These historical runs used the earlier one-step group-relative REINFORCE implementation. The 200
problems were excluded from warm-up and training, but inspected every 20 updates; they are therefore
a development set, not a pristine final test. Treat the numbers below as trends pending the
confirmatory multi-seed clipped-GRPO runs.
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
  evaluate_gsm8k.py  external-validity evaluation on the official GSM8K test split
  analyze_predictions.py paired bootstrap intervals and exact McNemar tests
  summarize_seeds.py aggregate independently trained seeds
  run_matrix.py      preregistered R0/R2-scalar/R2-local/R3 experiment matrix
  make_figures.py    report figures
tests/               unit tests (pytest)
results/             summaries of the sampling, warm-up and recovery experiments
runs/                config.json and log.jsonl for each training run
figures/             report figures (PNG and PDF)
```

Model weights (`checkpoints/`, `runs/*/model/`) and per-sample files are not committed.

## Reproduce

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-repro.txt
pip install -e .
python -m pytest -q

# 1. format warm-up
python scripts/sft_warmup.py --source self --epochs 3 --out checkpoints/warmup-self

# 2. Inspect, then execute the three-seed confirmatory matrix.
python scripts/run_matrix.py
python scripts/run_matrix.py --execute

# Optional exploratory E5 condition: train directly on planted-error prefixes.
python scripts/run_matrix.py --include-recovery
python scripts/run_matrix.py --include-recovery --execute

# 3. Planted-error test on the frozen final split.
python scripts/recovery_test.py --models base=checkpoints/warmup-self \
  R0=runs/confirmatory/r0_seed0/model \
  R2=runs/confirmatory/r2_local_seed0/model \
  R3=runs/confirmatory/r3_local_seed0/model --out results/recovery_confirmatory

# 4. External-validity benchmark. Use all 1,319 official test examples by default.
python scripts/evaluate_gsm8k.py --models \
  R0=runs/confirmatory/r0_seed0/model \
  R2=runs/confirmatory/r2_local_seed0/model \
  R3=runs/confirmatory/r3_local_seed0/model --out results/gsm8k_seed0

# 5. Paired final-test tests within a seed, then variation across seeds.
python scripts/analyze_predictions.py --predictions \
  R0=runs/confirmatory/r0_seed0/eval_predictions.jsonl \
  R2=runs/confirmatory/r2_local_seed0/eval_predictions.jsonl \
  R3=runs/confirmatory/r3_local_seed0/eval_predictions.jsonl \
  --split test --out results/paired_seed0.json
python scripts/summarize_seeds.py --groups \
  R0=runs/confirmatory/r0_seed0,runs/confirmatory/r0_seed1,runs/confirmatory/r0_seed2 \
  R2=runs/confirmatory/r2_local_seed0,runs/confirmatory/r2_local_seed1,runs/confirmatory/r2_local_seed2 \
  --out results/across_seeds.json
```

## Training details

- Custom loop, not TRL: step credit needs a different advantage on each step's tokens.
- Each update: 8 problems x 8 sampled answers, at temperature 1.0 with no top-k, top-p or
  repetition penalty, so the policy is the model's own distribution. This roughly doubled the share
  of groups with a learning signal compared with the model's default sampling settings
  (`results/sampling_*`).
- The default optimizer stores rollout-policy log probabilities, performs two policy epochs with
  the clipped GRPO surrogate (`epsilon=0.2`), averages tokens within each completion, and uses the
  DeepSeekMath positive KL estimator against a fixed reference policy (`beta=0.04`).
- `--algorithm legacy` retains the historical one-step objective solely for reproducing the
  exploratory results.
- `--credit-assignment scalar` broadcasts the configured scalar reward; `local` assigns each
  step-position advantage only to that step's tokens. Comparing R2-scalar and R2-local isolates
  reward information from assignment locality.
- `--reward R4 --injection-fraction 1` is the explicit E5 recovery-training condition. It prefixes
  each rollout with a planted arithmetic slip and rewards returning to the true path. This
  condition is exploratory and must not be described as successful until its frozen E4 results run.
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
The verifier now also parses the complete `lhs operator operand = result` equation and reports
equation-level accuracy separately from final-number accuracy.

Each run writes `split_manifest.json` with seeds, exact problem IDs, SHA-256 fingerprints, and
pairwise overlap counts. Recovery evaluation separates equation-verified genuine correction,
parsed-but-invalid false correction, unverified bare-value correction, and lucky rejoining.
