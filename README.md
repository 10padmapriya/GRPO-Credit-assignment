# Improving Credit Assignment in Long-Horizon GRPO Reasoning

DS-GA 1011 Natural Language Processing (NYU, Fall 2026), final project.
Nikitha Rajendran and Padmapriya Venkatesh.

Standard GRPO gives every token in a sampled answer the same final-answer advantage. On long
step-by-step problems, this rewards bad steps inside lucky answers and penalises good steps inside
failed ones. We verify every intermediate step, give each step's tokens their own credit, and
compare several credit rules in a controlled setting where the true value after every step is
known.

## Key findings

- **Step-level credit does not reliably beat outcome-only GRPO on the training-length task.** On
  the frozen 8-step test, all four main conditions score 64.9–67.9%.
- **Own-state (consistency) credit transfers best to longer problems**, but mainly because its
  answers finish. On the 12-step challenge, R3-local scores 32.2% against 23.5% for outcome-only R0.
  Among answers that finish within the token limit, all main conditions score about the same
  (36.6–38.6%).
- **Training makes models more consistent, not more self-correcting.** After a planted early
  mistake, R3-local carries the wrong value forward about half the time and never genuinely
  corrects it.
- **Training directly for recovery (R4) does not teach recovery.** It mostly learns false
  corrections and loses about 20 points of clean test accuracy.
- **No gain on GSM8K.** Every checkpoint scores 39.5–43.0%, the same as the 41.3% warm-up.

## Research questions

- **H1:** Does step-level credit learn faster or better than final-answer-only GRPO?
- **H2:** Does it help most on the hard step?
- **H3:** Does it change what the model does after a mistake: carry it on, or get back on track?

The contribution is a controlled comparison of credit-assignment rules, not a new algorithm.
Synthetic arithmetic is the testbed because it provides exact intermediate states and allows
controlled error injection. GSM8K is used separately as an external check.

## Setup

**Model.** Qwen2.5-0.5B-Instruct with the top 8 of 24 layers trained, starting from a shared
warm-up checkpoint (`warmup-self-colab-800`): a short supervised fine-tune on 800 of the model's
own fully correct answers.

**Task.** Arithmetic chains of 8 steps with operands up to 20 and one hard modulo step at
step 2 (`n8-mod@early-op20`). The model writes one equation per step and a final `Answer:` line:

```
Start with 6.                                    Step 1: 6 * 3 = 18
Step 1: multiply by 3.                           Step 2: 18 mod 5 = 3
Step 2: take the remainder when divided by 5.    ...
...                                              Step 8: 27 - 14 = 13
Step 8: subtract 14.                             Answer: 13
```

**Splits** (frozen, shared across all runs; each run records problem IDs and SHA-256 fingerprints
in `split_manifest.json`):

| Split | Seed | Problems | Steps |
|---|---|---:|---:|
| Development | 424242 | 200 | 8 |
| Final test | 515151 | 500 | 8 |
| Length challenge | 626262 | 200 | 12 |

**Step checks.** Each step is checked two ways:

| Absolute (matches the true value) | Own-state (follows from the model's previous value) | Label |
|---|---|---|
| pass | pass | correct |
| fail | fail | new error |
| fail | pass | propagated (correct arithmetic on a wrong value) |
| pass | fail | recovery |

**Credit conditions.**

| Condition | Credit | Seeds |
|---|---|---:|
| R0 | Final answer only (standard GRPO) | 3 |
| R1 | Steps before the first wrong step | 3 |
| R2-scalar | Mean absolute-step score mixed with the outcome, broadcast to all tokens | 3 |
| R2-local | Absolute-step score, credited to that step's tokens | 3 |
| R3-local | Own-state score, credited to that step's tokens | 3 |
| R4 | R2 plus a bonus for returning to the true path, trained on planted-error prefixes | 3 |

For the local conditions, a token in step *k* receives `0.5 * a_outcome + 0.5 * a_step_k`, with
both advantages normalised within the group of answers to the same problem. Tokens outside step
lines receive only `0.5 * a_outcome`. An answer with no readable `Answer:` line scores zero for
every step.

## Results

All numbers are percentages. Main conditions show mean ± sample SD over three seeds. Clipped GRPO,
100 updates, 8 prompts × 8 samples per update.

### Synthetic arithmetic

| Condition | 8-step test | 12-step challenge | Challenge finished | Challenge acc. if finished |
|---|---:|---:|---:|---:|
| Warm-up | 60.2 | 24.0 | 75.5 | 31.8 |
| R0 | 65.4 ± 2.0 | 23.5 ± 5.2 | 63.0 | 37.3 |
| R1 | 65.1 ± 3.7 | 20.5 ± 1.3 | 62.3 | 33.7 |
| R2-scalar | 65.2 ± 0.9 | 23.7 ± 4.2 | 65.0 | 37.0 |
| R2-local | 64.9 ± 2.1 | 27.7 ± 3.5 | 72.5 | 38.6 |
| R3-local | 67.9 ± 1.3 | 32.2 ± 0.3 | 87.8 | 36.6 |
| R4 | 45.3 ± 10.5 | 18.5 ± 4.0 | 77.3 | 24.0 |

"Finished" means the answer reached an `Answer:` line within the 320-token generation limit.

Paired tests on the same problems within each seed (bootstrap CIs, exact McNemar, Holm-corrected):

- R3-local beats R0 on the 12-step challenge by +11.5, +11.5 and +3.0 points. Seeds 0 and 1 are
  significant (Holm p = 0.0018 and 0.0026); seed 2 is not.
- On the 8-step test, R3-local beats R0 significantly only on seed 1 (+5.6, p = 0.007).
- R2-local versus R2-scalar changes sign across seeds on both splits.

### Planted errors

A wrong value is planted at step 1, 4 or 7 and the model continues from it. A *genuine*
correction returns to the true value with a verified equation. A *false* correction reaches the
true value with an invalid equation. The table shows early plants (step 1).

| Condition | Carried the error | Genuine correction | False correction |
|---|---:|---:|---:|
| Warm-up | 39.5 | 1.0 | 5.0 |
| R0 | 42.5 | 1.5 | 3.7 |
| R1 | 40.7 | 1.2 | 4.2 |
| R2-scalar | 41.2 | 1.3 | 3.8 |
| R2-local | 41.0 | 2.3 | 3.2 |
| R3-local | 50.0 | 0.0 | 3.0 |
| R4 | 25.5 | 1.2 | 14.8 |

Middle-plant returns occurred in at most 1.5% of cases for any checkpoint.
The only late returns were three equation-verified corrections in 200
cases (1.5%) for exploratory R4 seed 1.

### GSM8K

Greedy decoding on all 1,319 official test questions. Mean exact match:

| Warm-up | R0 | R1 | R2-scalar | R2-local | R3-local | R4 |
|---:|---:|---:|---:|---:|---:|---:|
| 41.3 | 40.6 | 40.6 | 40.7 | 41.2 | 42.3 | 40.8 |

No checkpoint differs from the warm-up after Holm correction (Holm p = 1.00 for every main
condition, and at least 0.39 for R1 and R4). No pairwise comparison within a seed reaches 0.05.

### Answers to the research questions

- **H1: not supported on the training-length task.** The 8-step results are within a few points
  of each other. The clear effect is R3-local's gain on the 12-step challenge, and that gain comes
  mostly from finishing more answers. R3-local finishes 86–89% on every seed, while the others
  finish 48–83%.
- **H2: not supported.** Hard-step (modulo) accuracy rises by about the same amount under every
  condition (76.3–78.0% on the test set). The share of problems whose first error is at the
  modulo step is 22.0–23.3% in every condition.
- **H3: training increases consistency, not correction.** R3-local, which rewards correct
  arithmetic on a wrong value, carries early mistakes the most (49–51.5% per seed) and never
  genuinely corrects one. R4 raises the share of traces that land on the true value, but through
  false corrections, and its clean test accuracy falls to 45.3%.

### Exploratory pilot

An earlier pilot used one seed per condition, a legacy one-step objective
(`--algorithm legacy`), and a development set inspected during training. It is not
confirmatory. Final development accuracy: warm-up 51.5%, R0 63.0%, R2-local 68.0%,
R3-local 66.0%. A paired re-evaluation on 1,000 problems found no significant difference from R0
(McNemar p = 0.12 for R2-local, 0.93 for R3-local). The pilot's suggestion that step credit
shifts first errors onto the modulo step does not replicate in the confirmatory runs.
Pilot figures: `figures/fig1_accuracy`, `fig2_hard_vs_easy` and `fig3_recovery` (PNG and PDF).

## Notes

### GSM8K scorer fix

Qwen usually ends GSM8K answers with `\boxed{n}` rather than an `Answer:` line. The original
parser read only `Answer:` lines, so most answers were marked unparsed and accuracy appeared to be
12.5–18%. `grpo_credit/benchmarks.py` now falls back to the last `\boxed{}` number, allowing
thousands separators, a leading `$` and a trailing `\text{}` unit. An `Answer:` line still takes
precedence. Over all 18,466 completions, the parse rate rose from 34.0% to 87.4%.

No model was re-run; `scripts/rescore_gsm8k.py` and `scripts/consolidate_gsm8k.py` re-score the
saved completions, and the original scores are kept as `*_answer_line_only.*`. The corrected
results are in `results/merged/gsm8k_all_runs_corrected.json` and
`figures/gsm8k_all_runs_corrected.svg`.

> **Old-scorer files.** `figures/confirmatory_gsm8k.{png,pdf}`,
> `results/merged/gsm8k_paired.json` and `results/merged/gsm8k_nikitha_holm.json` predate the fix
> and show the old, too-low accuracies. Do not cite them.

### Hardware

| Runs | Device | Software |
|---|---|---|
| R0 seed 0; R2-scalar and R2-local seeds 0–2; R1 seeds 0–2; R4 seeds 1–2 | Colab CUDA | PyTorch 2.14.1, transformers 4.57.3 |
| R0 seeds 1–2; R3-local seeds 0–2; R4 seed 0 | Apple MPS | PyTorch 2.15.0, transformers 4.57.0 |

Configurations, the warm-up checkpoint and the data splits are identical, and development accuracy
at update 0 matches exactly (57.0%). Floating-point differences still make training trajectories
diverge. Because R3-local was trained only on MPS, its comparison with R0 cannot fully separate a
platform effect from seed variation. Each run's `manifest.json` records the exact package versions.

## Repository layout

```
grpo_credit/          library code
  tasks.py              problem generator and prompts
  verifier.py           step parser, absolute and own-state checks, step labels
  rewards.py            reward conditions R0–R4
  credit.py             group-normalised advantages and per-token credit
  inject.py             planted-error prefixes and continuation scoring
  benchmarks.py         GSM8K prompts, gold answers and answer extraction
  stats.py              accuracy, label shares and useful-group summaries
  warmup.py, hf.py      warm-up problem sets; Hugging Face sampling helper
scripts/
  build_dataset.py, audit_dataset.py      build splits; audit overlap and fingerprints
  base_rate.py                            sampling diagnostics before training
  sft_warmup.py                           supervised warm-up
  train_grpo.py                           GRPO training loop with per-token credit
  run_matrix.py, teammate_train.sh        experiment matrix and training queue
  recovery_test.py                        planted-error evaluation
  evaluate_gsm8k.py                       GSM8K evaluation
  rescore_gsm8k.py, consolidate_gsm8k.py  GSM8K re-scoring and all-checkpoint analysis
  analyze_predictions.py                  paired bootstrap CIs and exact McNemar tests
  summarize_seeds.py                      across-seed summaries
  summarize_extension_runs.py             R1 and R4 summary
  report_tables.py, report_figures.py     report tables and figures from saved predictions
  make_figures.py                         pilot and confirmatory figures
tests/                unit tests (pytest)
runs/confirmatory/    per-run config, logs, manifests and test/challenge predictions
results/              evaluation outputs (recovery_*, gsm8k_*, merged/, report/)
figures/              figures (PNG, PDF, SVG)
REFERENCES.md         related work and claim boundaries
```

Where to find each result:

| Result | Location |
|---|---|
| Main and paired tables | `results/report/report_tables.md` |
| R1 and R4 summary | `results/merged/r1_r4_extensions.json` |
| Planted-error results | `results/recovery_nikitha/`, `results/recovery_teammate/`, `results/recovery_extra/` |
| GSM8K results (corrected) | `results/merged/gsm8k_all_runs_corrected.json` |
| Report figures | `results/report/fig_*.{png,pdf}`, `figures/confirmatory_*.{png,pdf}` |

### Model checkpoints

Model weights are not stored in git. All 19 checkpoints (warm-up, plus R0, R1, R2-scalar,
R2-local, R3-local and R4 for seeds 0–2) are on Hugging Face at
[`nikitha0710/grpo_checkpoints`](https://huggingface.co/nikitha0710/grpo_checkpoints), one folder
per run (for example `r3_local_seed0/`). SHA-256 hashes are recorded in
`results/hf_checkpoint_upload.json`.

```bash
# Downloads to checkpoints/hf/r3_local_seed0/, which can be passed to any --models argument.
hf download nikitha0710/grpo_checkpoints --include "r3_local_seed0/*" --local-dir checkpoints/hf
```

## Reproducing

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements-repro.txt
pip install -e .
python -m pytest -q
```

Tables and figures can be regenerated from the saved predictions without a model or GPU:

```bash
python scripts/report_tables.py
python scripts/report_figures.py
```

To retrain and re-evaluate:

```bash
# 1. Warm-up. Alternatively, download warmup-self-colab-800 from Hugging Face into checkpoints/.
python scripts/sft_warmup.py --source self --epochs 3 --out checkpoints/warmup-self-colab-800

# 2. Inspect the three-seed matrix, then run it (add --include-recovery for R4).
python scripts/run_matrix.py
python scripts/run_matrix.py --execute

# 3. Planted-error evaluation on the frozen test split.
python scripts/recovery_test.py --dataset-seed 515151 --n 200 \
  --models base=checkpoints/warmup-self-colab-800 \
           R0=runs/confirmatory/r0_seed0/model \
           R3=runs/confirmatory/r3_local_seed0/model \
  --out results/recovery_example

# 4. GSM8K on all 1,319 test questions.
python scripts/evaluate_gsm8k.py \
  --models R0=runs/confirmatory/r0_seed0/model R3=runs/confirmatory/r3_local_seed0/model \
  --out results/gsm8k_example

# 5. Paired tests within one seed.
python scripts/analyze_predictions.py --split test --out results/paired_example.json \
  --predictions R0=runs/confirmatory/r0_seed0/eval_predictions.jsonl \
                R3=runs/confirmatory/r3_local_seed0/eval_predictions.jsonl
```

## Implementation details

**Training.**
- A custom training loop instead of TRL, because step credit needs a different advantage on each
  step's tokens.
- Each update samples 8 answers for each of 8 problems at temperature 1.0, with no top-k, top-p
  or repetition penalty, so samples come from the model's own distribution. This roughly doubled
  the share of groups with a learning signal (`results/sampling_*`).
- Clipped GRPO surrogate (ε = 0.2) with two policy epochs per batch. Tokens are averaged within
  each completion.
- A KL penalty (β = 0.04, DeepSeekMath estimator) against the frozen fp32 warm-up.
- fp32 with the top 8 layers trained and embeddings frozen, gradient checkpointing, gradient
  clipping at 1.0, AdamW with learning rate 3e-6, and a 320-token generation limit.

**Options.**
- `--credit-assignment scalar` broadcasts one reward to all tokens; `local` assigns each step's
  advantage to that step's tokens only.
- `--reward R4 --injection-fraction 1` trains on planted-error prefixes. The R4 bonus checks only
  the state, not the equation, which is why R4 learns false corrections.
- `--algorithm legacy` reproduces the pilot's one-step objective.

**Warm-up.** The base model's own correct answers are rewritten as `Step k: a op b = result`
lines. Stating the number of steps in the prompt raised the finished rate to 94–100%
(`results/stopfix_*`).

**Parsing.** The parser reads `Step k:` lines and the last `Answer:` line. It takes the last
integer on a step line, so `Step 2: 21 + 12 = 33` reads as 33. If a step number appears twice,
the first occurrence is used. `Parsed.spans` gives each step's character span, which per-token
credit uses. The verifier also checks the full `a op b = result` equation, which is how the
planted-error evaluation separates genuine corrections from false ones.

## Limitations

- **One task.** All training uses one 8-step task with the modulo at step 2. The challenge tests
  12-step transfer only within the same generator.
- **Seeds and hardware.** There are three seeds per condition, and the runs are split across two
  hardware platforms.
- **Length control.** The 320-token limit means challenge accuracy partly measures whether the
  model finishes.
- **GSM8K** provides only final-answer labels.
- **Traces.** Generated traces are evidence about behaviour, not a faithful account of the model's
  internal computation.
