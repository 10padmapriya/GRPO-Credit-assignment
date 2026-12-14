# Improving Credit Assignment in Long-Horizon GRPO Reasoning

> Working report draft. Historical exploratory results are separated from
> confirmatory results. Confirmatory numbers below are taken from saved logs,
> prediction files, and the evaluation summaries named in each section.

## Abstract

Outcome-based reinforcement learning for language-model reasoning assigns credit from
the final answer to an entire sampled completion. This can reinforce incorrect
intermediate work in a successful answer and penalize correct prefixes in an
unsuccessful one. We study this credit-assignment problem in deterministic arithmetic
chains where every latent state is exactly known. Holding the model, prompts, sampled
rollouts, and clipped group-relative policy optimizer fixed, we compare outcome-only
credit (R0), scalar absolute-state reward (R2-scalar), token-local absolute-state credit
(R2-local), and token-local own-state transition consistency (R3-local). We additionally
intervene by planting incorrect states and measuring propagation, lucky rejoining, and
equation-verified correction. A frozen longer-chain challenge set and GSM8K evaluate
whether effects transfer beyond the training distribution. On the frozen 8-step test,
R0, R2-scalar, R2-local, and R3-local finish close together (means 65.4%, 65.2%,
64.9%, and 67.9%). The stable separation is on the 12-step challenge, where R3-local
averages 32.2% against 23.5% for R0. Among challenge answers that finish within the
token budget, however, all four conditions are about 37% accurate, so much of that gap
reflects reliably finishing longer chains rather than more accurate steps.
Planted-error continuations mostly carry the planted mistake. Genuine correction stays
rare. GSM8K exact match (about 41% for every model) stays at the warm-up rate and does
not show a credit-rule gain.

## 1. Research question and contribution

The primary question is not whether process rewards can be used in GRPO; prior work
already establishes that. The question is:

> When reward information and token assignment are separated under controlled,
> deterministic verification, which credit rule improves final accuracy, hard-step
> accuracy, and behavior after an error?

The contribution is a controlled mechanistic comparison:

1. R2-scalar versus R2-local separates richer reward information from locality.
2. R2-local versus R3-local separates absolute correctness from conditional
   consistency.
3. Planted-state interventions distinguish correction, propagation, and accidental
   rejoining.
4. Full-equation diagnostics distinguish a correct final number from valid written
   arithmetic.

We do not claim a new process-GRPO algorithm or broad mathematical-reasoning
improvement without confirmatory benchmark evidence.

## 2. Related work and claim boundaries

Math-Shepherd estimates whether a solution prefix can eventually produce a correct
answer using automated continuation labels [1]. This is future-solvability
supervision, not the exact local-state check used by R2.

Rewarding Progress defines process reward through changes in prover-estimated success
probability [2]. R3 instead deterministically checks whether a transition follows from
the model's own previous reported state; the two methods should not be equated.

DeepSeekMath introduces GRPO with a clipped importance-ratio objective and a
reference-policy KL term [3]. Our confirmatory implementation follows this optimizer
structure while retaining top-layer-only training for memory reasons.

Save the Good Prefix motivates preserving correct prefixes while repairing later
reasoning [4]. We cite it as related work; the core R0–R3 study does not implement its
training algorithm. The optional E5 condition directly trains continuation from a
planted error but is not equivalent to that paper.

Beyond the First Error argues that evaluation should examine reasoning after the first
mistake [5]. Our E4 intervention and post-error labels operationalize that recommendation.

Outcome-only GRPO can induce implicit process-sensitive credit through shared-prefix
statistics [6]. Therefore, R0 is not a process-free strawman and process credit itself
is not our novelty claim.

Reward Granularity distinguishes outcome-, step-, and token-level reward designs [7].
Our scalar/local ablation is necessary because reward information and assignment
location are separate experimental variables.

## 3. Data

### 3.1 Controlled arithmetic

Training examples are generated dynamically. The main configuration,
`n8-mod@early-op20`, contains:

- eight ordered operations;
- addition, subtraction, and multiplication as common operations;
- one modulo operation at step 2;
- operands at most 20;
- latent values bounded at 10,000.

Python stores the exact state after each operation. Each run uses 800 unique training
problems and eight rollouts per problem, for 6,400 sampled training completions.

The split policy is:

- development: fixed seed `424242`, inspected during training;
- final test: fixed seed `515151`, evaluated once after training;
- length challenge: 12-step chains, seed `626262`, evaluated once;
- training: seed `1000 + training_seed`, excluding all evaluation keys.

Every run writes split IDs, SHA-256 fingerprints, and overlap counts.

An automated audit of the confirmatory splits found no duplicate examples within
any split and no overlap between train, development, test, and challenge sets.
All generated transitions recomputed exactly, all states remained in the configured
range, and every modulo operation was nontrivial and occurred at the intended second
step. The 500-example test set has a worst-case normal-approximation 95% accuracy
half-width of 4.38 percentage points; the 200-example development and challenge sets
each have a 6.93-point half-width. Paired comparisons use the prediction-level
bootstrap rather than these unpaired worst-case bounds.

### 3.2 GSM8K

We use the official GSM8K `main/test` split for external validity [8]. GSM8K is
outcome-verifiable but does not provide the exact latent state sequence required by
R2/R3. We therefore report final-answer exact match and parse rate, not synthetic
step-state metrics.

## 4. Model and optimization

The policy is Qwen2.5-0.5B-Instruct. It has 24 transformer layers, hidden size 896,
14 attention heads, and two key-value heads. For local hardware feasibility, input
embeddings and the tied language-model head are frozen, the bottom 16 layers are
frozen, and the top eight layers are trained.

For each prompt, the policy samples eight completions at temperature 1.0 without
top-k or top-p truncation. Advantages are normalized within these eight completions.

For rollout policy \(\pi_{\mathrm{old}}\), reference policy \(\pi_{\mathrm{ref}}\),
and token-specific advantage \(A_{i,t}\), the confirmatory objective is:

\[
\mathcal{L} =
-\frac{1}{B}\sum_i\frac{1}{|o_i|}\sum_t
\min\left(r_{i,t}A_{i,t},
\operatorname{clip}(r_{i,t},1-\epsilon,1+\epsilon)A_{i,t}\right)
+ \beta D_{i,t},
\]

where

\[
r_{i,t} =
\frac{\pi_\theta(o_{i,t}\mid q_i,o_{i,<t})}
{\pi_{\mathrm{old}}(o_{i,t}\mid q_i,o_{i,<t})},
\]

\[
D_{i,t} =
\exp(\log\pi_{\mathrm{ref}}-\log\pi_\theta)
-(\log\pi_{\mathrm{ref}}-\log\pi_\theta)-1.
\]

We use \(\epsilon=0.2\), \(\beta=0.04\), two policy epochs, AdamW with learning
rate \(3\times10^{-6}\), and gradient-norm clipping at 1.0.

The historical exploratory runs used one-step group-relative REINFORCE without the
ratio, clipping, or reference KL. They are retained only for provenance.

## 5. Credit conditions

- **R0:** normalized final-answer advantage is assigned to every completion token.
- **R2-scalar:** `0.5 × outcome + 0.5 × mean absolute-state score` is normalized once
  and broadcast to all tokens.
- **R2-local:** step-\(k\) tokens receive `0.5 × outcome advantage + 0.5 ×
  step-k absolute-state advantage`.
- **R3-local:** step-\(k\) tokens receive the same mixture, but the step score checks
  whether the result follows from the model's own previous reported state.
- **R4/E5, exploratory:** rollouts are prefixed with a planted wrong state and
  recovery receives an explicit bonus.

R3 measures consistency, not truth. It can reward coherent propagation of an error.

## 6. Evaluation

Primary metrics are final-answer accuracy and all-steps-correct accuracy. Diagnostic
metrics include:

- accuracy by step position;
- modulo versus common-operation accuracy;
- correct, new-error, propagated, and recovery label shares;
- first-error position;
- correct answer despite an incorrect step;
- parse, missing-answer, extra-step, and format rates;
- equation parse, arithmetic, requested-operation, chain, and full-equation accuracy;
- informative reward-group rate;
- runtime, token count, gradient norm, clipping fraction, and reference KL.

For planted-error evaluation we report:

- propagation to the end;
- lucky rejoining caused by a many-to-one operation such as modulo;
- genuine correction with a valid complete equation;
- false correction with a parsed but invalid or miscopied equation;
- unverified correction where only a bare value is present.

All model comparisons use identical problem IDs. We report percentile paired-bootstrap
confidence intervals and exact McNemar tests. Across-seed results report the three
individual values, mean, and sample standard deviation. Statistical tests are
secondary to effect sizes and confidence intervals.

## 7. Results

### 7.1 Historical exploratory results

These results used one training seed, the legacy optimizer, and a repeatedly inspected
development set. They are not confirmatory.

| Model | Final accuracy |
|---|---:|
| Warm-up checkpoint | 51.5% |
| R0 legacy | 63.0% |
| R2-local legacy | 68.0% |
| R3-local legacy | 66.0% |

R3 propagated planted errors most consistently. No model demonstrated reliable
equation-verified correction. A later paired re-evaluation of the saved checkpoints on
1,000 development-seed problems (52.8% warm-up, R0 65.6%, R2 67.5%, R3 65.8%) found no
significant overall difference from R0 (exact McNemar p = 0.12 for R2, 0.93 for R3) but a
shift in where the first error occurs: fewer first errors after the modulo step (R0
12.1%, R2 9.3%, R3 9.2%; p = 0.001 and 0.0004) and more at it (21.6%, 22.9%, 24.7%;
p = 0.043 and 0.001). These observations motivated, but do not answer, the
confirmatory study. Under the confirmatory optimizer, the share of test problems whose
first error is at the modulo step is 22.0–23.3% for all four main conditions, so this
exploratory trade-off does not replicate.

### 7.2 Confirmatory controlled arithmetic

Final test accuracy is the single post-training evaluation on the frozen 500-problem
test split. Across-seed summaries are in `results/merged/across_seeds_test.json`.
Paired intervals and exact McNemar tests are in `results/merged/seed{0,1,2}_test.json`.
Holm adjustment is applied separately within each seed's six pairwise contrasts and
stored in `results/merged/holm_paired.json`.

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Warm-up | 60.2 | 60.2 | 60.2 | 60.2 | — |
| R0 | 67.6 | 63.8 | 64.8 | 65.4 | 2.0 |
| R2-scalar | 65.6 | 65.8 | 64.2 | 65.2 | 0.9 |
| R2-local | 64.8 | 62.8 | 67.0 | 64.9 | 2.1 |
| R3-local | 67.6 | 69.4 | 66.8 | 67.9 | 1.3 |
| R4 seed 0 | 47.6 | — | — | 47.6 | — |

Hard-step accuracy on the test set rises from 72.4% at warm-up to means of 76.3%
(R0), 77.3% (R2-scalar), 77.5% (R2-local), and 78.0% (R3-local). All-steps-correct
accuracy tracks final accuracy closely: R0 64.3%, R2-scalar 64.1%, R2-local 63.5%,
R3-local 67.5%.

Mean test differences are small. R2-scalar minus R0 is −0.2 points (seeds −2.0,
+2.0, −0.6). R2-local minus R0 is −0.5 (−2.8, −1.0, +2.2). R2-local minus
R2-scalar is −0.3 (−0.8, −3.0, +2.8). R3-local minus R0 is +2.5 (0.0, +5.6, +2.0).
R3-local minus R2-local is +3.1 (+2.8, +6.6, −0.2).

Paired test contrasts, with the named difference equal to the left model minus the
right model:

| Seed | Contrast | Difference | 95% CI | McNemar p | Holm p |
|---|---|---:|---|---:|---:|
| 0 | R0 − R2-scalar | +2.0 | [−1.8, +5.8] | 0.358 | 1.000 |
| 0 | R0 − R2-local | +2.8 | [−0.6, +6.2] | 0.141 | 0.843 |
| 0 | R0 − R3 | 0.0 | [−3.6, +3.6] | 1.000 | 1.000 |
| 0 | R2-scalar − R2-local | +0.8 | [−2.8, +4.6] | 0.755 | 1.000 |
| 0 | R2-scalar − R3 | −2.0 | [−5.6, +1.6] | 0.332 | 1.000 |
| 0 | R2-local − R3 | −2.8 | [−6.4, +0.8] | 0.161 | 0.843 |
| 1 | R0 − R3 | −5.6 | [−9.6, −1.8] | 0.0066 | 0.033 |
| 1 | R0 − R2-scalar | −2.0 | [−6.2, +2.2] | 0.399 | 0.799 |
| 1 | R0 − R2-local | +1.0 | [−3.2, +5.2] | 0.714 | 0.799 |
| 1 | R3 − R2-scalar | +3.6 | [+0.2, +7.0] | 0.050 | 0.202 |
| 1 | R3 − R2-local | +6.6 | [+2.8, +10.4] | 0.0012 | 0.007 |
| 1 | R2-scalar − R2-local | +3.0 | [−0.2, +6.2] | 0.086 | 0.259 |
| 2 | R0 − R3 | −2.0 | [−5.2, +1.2] | 0.282 | 0.940 |
| 2 | R0 − R2-scalar | +0.6 | [−2.8, +4.0] | 0.820 | 1.000 |
| 2 | R0 − R2-local | −2.2 | [−5.6, +1.0] | 0.235 | 0.940 |
| 2 | R3 − R2-scalar | +2.6 | [−1.0, +6.0] | 0.188 | 0.937 |
| 2 | R3 − R2-local | −0.2 | [−3.6, +3.2] | 1.000 | 1.000 |
| 2 | R2-scalar − R2-local | −2.8 | [−6.2, +0.6] | 0.130 | 0.781 |

Only two test contrasts survive Holm correction at 0.05, both on seed 1: R3-local
above R0, and R3-local above R2-local. Seed 0 ties R0 and R3. Seed 2 does not
separate the four main conditions. R2-local does not beat R2-scalar on any seed.
The in-distribution test set therefore does not support a token-local R2 advantage,
and the R3 test advantage is not stable across seeds.

One recovered test problem shows the warm-up failure mode. On
`n8-mod@early-op20-test-0`, the true chain starts `11 + 13 = 24`, then
`24 mod 9 = 6`. Warm-up writes `24 mod 9 = 0` and finishes at 1248. R0 seed 0
writes the correct modulo step and finishes at 1440.

Problem-type rates from the same frozen predictions are in
`results/problem_type_analysis.md`. Warm-up solves 301 of 500 test problems and
fails 199. Mean recovery of those failures is 35.3% for R0, 32.5% for R2-scalar,
31.0% for R2-local, and 35.2% for R3-local. Mean loss of warm-up successes is
14.7%, 13.2%, 12.7%, and 10.4%. R3's extra test accuracy is mostly retention of
problems warm-up already solved, not a larger repair of early modulo failures.

### 7.3 Length challenge

The challenge split is 200 frozen 12-step problems. Improvement here is length
transfer inside the synthetic arithmetic task.

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD | Finished mean |
|---|---:|---:|---:|---:|---:|---:|
| Warm-up | 24.0 | 24.0 | 24.0 | 24.0 | — | 75.5 |
| R0 | 20.5 | 20.5 | 29.5 | 23.5 | 5.2 | 63.0 |
| R2-scalar | 21.5 | 28.5 | 21.0 | 23.7 | 4.2 | 65.0 |
| R2-local | 28.0 | 24.0 | 31.0 | 27.7 | 3.5 | 72.5 |
| R3-local | 32.0 | 32.0 | 32.5 | 32.2 | 0.3 | 87.8 |
| R4 seed 0 | 20.0 | — | — | 20.0 | — | 81.0 |

Challenge hard-step accuracy is already high after training: warm-up 66.5%, R0
74.3%, R2-scalar 73.5%, R2-local 74.2%, R3-local 73.7%. The answer-accuracy gap is
therefore not a hard-step gap. R0 finishes fewer challenge traces than warm-up.

Finishing explains most of the answer-accuracy gap. Accuracy among challenge answers
that finish within the 320-token budget is 37.3% for R0 (seeds 39.0, 35.7, 37.3),
37.0% for R2-scalar (43.0, 34.5, 33.6), 38.6% for R2-local (33.9, 42.1, 39.7), and
36.6% for R3-local (36.0, 37.2, 36.7), against 31.8% for the warm-up. R3-local
finishes 86–89% of challenge answers on every seed, while the other conditions finish
50–83% with large seed variation; the R0 seed that finished most often (seed 2, 79%)
also has the highest R0 challenge accuracy (29.5%). The challenge result therefore
supports transition-consistency credit producing compact, reliably terminated output
on longer chains more than it supports more accurate reasoning on those chains
(`results/report/fig_challenge_finishing.png`, from `scripts/report_figures.py`).

Mean challenge differences: R2-scalar minus R0 = +0.2 (+1.0, +8.0, −8.5);
R2-local minus R0 = +4.2 (+7.5, +3.5, +1.5); R3-local minus R0 = +8.7
(+11.5, +11.5, +3.0); R2-local minus R2-scalar = +4.0 (+6.5, −4.5, +10.0);
R3-local minus R2-local = +4.5 (+4.0, +8.0, +1.5).

| Seed | Contrast | Difference | 95% CI | McNemar p | Holm p |
|---|---|---:|---|---:|---:|
| 0 | R0 − R2-scalar | −1.0 | [−5.0, +3.0] | 0.815 | 0.815 |
| 0 | R0 − R2-local | −7.5 | [−13.5, −1.5] | 0.020 | 0.080 |
| 0 | R0 − R3 | −11.5 | [−17.5, −5.5] | 0.0003 | 0.0018 |
| 0 | R2-scalar − R2-local | −6.5 | [−13.0, 0.0] | 0.066 | 0.198 |
| 0 | R2-scalar − R3 | −10.5 | [−16.5, −4.5] | 0.0011 | 0.0053 |
| 0 | R2-local − R3 | −4.0 | [−9.5, +1.5] | 0.215 | 0.431 |
| 1 | R0 − R3 | −11.5 | [−17.5, −5.5] | 0.0004 | 0.0026 |
| 1 | R0 − R2-scalar | −8.0 | [−14.0, −2.0] | 0.014 | 0.069 |
| 1 | R0 − R2-local | −3.5 | [−9.0, +1.5] | 0.265 | 0.530 |
| 1 | R3 − R2-scalar | +3.5 | [−2.0, +9.0] | 0.281 | 0.530 |
| 1 | R3 − R2-local | +8.0 | [+1.5, +14.5] | 0.023 | 0.091 |
| 1 | R2-scalar − R2-local | +4.5 | [−1.0, +10.0] | 0.150 | 0.449 |
| 2 | R0 − R3 | −3.0 | [−8.5, +2.5] | 0.377 | 1.000 |
| 2 | R0 − R2-scalar | +8.5 | [+3.5, +14.0] | 0.0033 | 0.013 |
| 2 | R0 − R2-local | −1.5 | [−7.0, +4.0] | 0.711 | 1.000 |
| 2 | R3 − R2-scalar | +11.5 | [+5.5, +17.5] | 0.0003 | 0.0018 |
| 2 | R3 − R2-local | +1.5 | [−4.0, +7.0] | 0.728 | 1.000 |
| 2 | R2-scalar − R2-local | −10.0 | [−15.5, −4.5] | 0.0005 | 0.0027 |

Holm-corrected challenge results that remain below 0.05 are: R3 above R0 on seeds
0 and 1; R3 above R2-scalar on seeds 0 and 2; R2-local above R2-scalar on seed 2;
and R0 above R2-scalar on seed 2. The R3 advantage over R0 is large on seeds 0 and
1 and smaller on seed 2, where the interval includes zero. R2-local's challenge
advantage over R2-scalar changes sign on seed 1.

On `n12-mod@early-op20-challenge-1`, warm-up does not finish. R0 seed 0 is also
incorrect. R3 seed 0 finishes the 12-step chain and answers 1425.

Challenge problem types in `results/problem_type_analysis.md` locate the gain.
Warm-up solves 48 challenge problems and fails 152. R3 recovers 17.3% of warm-up
failures and loses 20.8% of warm-up successes. R0 recovers 10.1% and loses 34.0%.
The extra R3 accuracy is larger on later mistakes, unfinished traces, and retained
warm-up successes than on the early modulo step.

### 7.4 GSM8K

GSM8K is the official `main/test` split, 1,319 problems, greedy decoding with a
512-token budget, exact match against the numeric gold answer. Summaries are
`results/gsm8k_teammate/summary.json` and `results/gsm8k_nikitha/summary.json`.

The answer parser was corrected before these numbers were computed. The prompt asks
for an `Answer:` line, but Qwen2.5-Instruct usually ends GSM8K solutions with
`\boxed{n}`. The first scorer read only `Answer:` lines, so 60–70% of completions
were unparsed and exact match was reported as 12.5–18.0%. `predicted_answer` now falls
back to the last numeric `\boxed{}` when no `Answer:` line exists, and
`scripts/rescore_gsm8k.py` re-scored the saved completions without regenerating them.
The original answer-line-only scores are kept as `*_answer_line_only.*`.

| Model | Exact match | 95% CI | Parse rate |
|---|---:|---|---:|
| Warm-up | 41.3 | [38.7, 44.0] | 88.9 |
| R0 seed 0 | 40.6 | [37.9, 43.3] | 88.2 |
| R0 seed 1 | 39.8 | [37.1, 42.3] | 87.8 |
| R0 seed 2 | 41.5 | [38.8, 44.1] | 87.8 |
| R2-scalar seed 0 | 40.5 | [37.8, 43.1] | 85.2 |
| R2-scalar seed 1 | 41.1 | [38.5, 43.7] | 86.3 |
| R2-scalar seed 2 | 40.6 | [38.0, 43.3] | 86.4 |
| R2-local seed 0 | 41.2 | [38.6, 43.9] | 86.9 |
| R2-local seed 1 | 40.9 | [38.2, 43.4] | 87.6 |
| R2-local seed 2 | 41.5 | [38.8, 44.2] | 88.8 |
| R3-local seed 0 | 43.0 | [40.3, 45.6] | 89.1 |
| R3-local seed 1 | 42.2 | [39.6, 44.9] | 88.9 |
| R3-local seed 2 | 41.6 | [39.0, 44.4] | 87.0 |
| R4 seed 0 | 40.7 | [38.1, 43.4] | 84.6 |

Seed means are R0 40.6%, R2-scalar 40.7%, R2-local 41.2%, and R3-local 42.3%, against
41.3% for the warm-up. In paired comparisons with the warm-up on the same 1,319
problems, every trained checkpoint lies within 1.7 points of it; the largest gaps are
R3-local seed 0 at +1.7 points (95% CI
[-0.3, +3.6], McNemar p = 0.12) and R0 seed 1 at
-1.5 points (CI [-3.3, +0.3], p = 0.12). No
contrast survives Holm correction across the thirteen warm-up comparisons (Holm
p = 1.00 for every one). The two contrasts that appeared significant under the
answer-line-only scorer (R3 seed 1 above and R0 seed 0 below the warm-up) were parsing
artifacts. Training on synthetic arithmetic chains neither helps nor hurts GSM8K.

### 7.5 Planted-error behavior and explicit recovery training

The planted-error evaluation uses the frozen test seed `515151`, 200 problems, and
early, middle, and late plants. New continuations for R0 seed 0 and the six R2
models are in `results/recovery_nikitha/`. The other confirmatory continuations are
in `results/recovery_teammate/`. Every new continuation finished on at least 99.5%
of cases, and none of the 4,200 new rows is an empty or non-step string.

Early-plant rates:

| Model | Recovered | Genuine correction | False correction | Carried | Answer correct |
|---|---:|---:|---:|---:|---:|
| Warm-up | 15.0 | 1.0 | 5.0 | 39.5 | 11.5 |
| R0 seed 0 | 14.5 | 1.5 | 3.5 | 43.0 | 13.0 |
| R0 seed 1 | 14.5 | 1.5 | 4.0 | 43.5 | 11.5 |
| R0 seed 2 | 14.0 | 1.5 | 3.5 | 41.0 | 11.5 |
| R2-scalar seed 0 | 12.5 | 1.0 | 2.0 | 42.5 | 11.0 |
| R2-scalar seed 1 | 17.0 | 2.5 | 5.0 | 35.5 | 15.5 |
| R2-scalar seed 2 | 14.5 | 0.5 | 4.5 | 45.5 | 12.0 |
| R2-local seed 0 | 15.0 | 3.5 | 2.5 | 41.0 | 13.0 |
| R2-local seed 1 | 15.0 | 2.5 | 3.5 | 40.0 | 12.5 |
| R2-local seed 2 | 14.0 | 1.0 | 3.5 | 42.0 | 11.0 |
| R3 seed 0 | 11.0 | 0.0 | 2.0 | 49.5 | 10.0 |
| R3 seed 1 | 12.5 | 0.0 | 3.5 | 49.0 | 11.5 |
| R3 seed 2 | 13.0 | 0.0 | 3.5 | 51.5 | 12.0 |
| R4 seed 0 | 23.0 | 0.0 | 14.5 | 25.0 | 18.0 |

Middle and late plants almost never recover. Across the new R0 and R2 runs,
middle-plant recovery is at most 1.0% and late-plant recovery is 0. The dominant
middle and late behavior is carrying the planted value forward.

A carried early plant on R0 seed 0, problem `n8-mod@early-op20-test-0`, starts from
the planted `Step 1: 11 + 13 = 28` instead of 24. The continuation is
`Step 2: 28 mod 9 = 1`, then consistent later arithmetic, and ends at
`Answer: 1280`. The true answer is 1440. The model stays consistent with the
wrong prefix.

A genuine correction is rarer. On the same model and early plant, problem
`n8-mod@early-op20-test-85` later writes a value that returns to the true state
with a verified equation. That label is `fixed`, and the continuation ends at
`Answer: 95`. Genuine correction on early plants is at most 3.5% in the new runs
and 0% for every R3 seed.

R4 seed 0 does not establish learned recovery. Its early recovered rate is 23.0%,
but genuine correction is 0% and false correction is 14.5%. Clean test accuracy
falls to 47.6%, and challenge accuracy is 20.0%. The higher recovered count is
not equation-verified correction, and it comes with a large clean-test loss.

### 7.6 Answers to the credit-assignment questions

Which problems need localized rewards, and what does outcome-only training miss?
On the 8-step test set, localized R2 credit is not required for the observed
accuracy. R2-local is slightly below R2-scalar and R0, the seed differences change
sign, and early modulo failures are repaired at similar rates by R0, R2, and R3.
The problems that benefit from localized credit are the longer challenge chains:
traces warm-up already solved, traces that fail after a correct hard step, and
traces that never finish. Outcome-only R0 does not miss a unique test-set problem
type. It misses length transfer. Challenge accuracy stays at 23.5%, finished rate
falls to 63.0%, and R0 solves none of the 9 challenge problems that warm-up left
unfinished with no readable step error.

Does a correct step after an earlier mistake receive reward? Under R3, yes, when
that later step follows from the model's own previous reported state. R3 scores
transition consistency, not absolute truth, so a coherent continuation after a
mistake can still receive step credit. R2 scores absolute state correctness, so a
later step is rewarded only when the written state matches the true state. The
planted-error traces show what the trained models actually do after a planted
mistake: they usually continue consistently from the wrong value. R3 carries the
early plant on about half of the cases and records no genuine early correction.

Can recovery be taught? Not by the R4 run available here. R4 increases the share
of early traces labelled recovered, but genuine correction stays at zero, false
correction rises to 14.5%, and clean test accuracy drops from the warm-up and R0
range to 47.6%. A recovery claim needs verified correction without that clean-test
loss. The current R4 result does not meet that standard.

## Figures

The December 9 exploratory plots `figures/fig1_accuracy`, `figures/fig2_hard_vs_easy`,
and `figures/fig3_recovery` are left unchanged. Confirmatory figures from the saved
logs and evaluation summaries are:

- `figures/confirmatory_test.png` and `.pdf`: frozen 8-step test accuracy for R0,
  R2-scalar, R2-local, and R3-local, with the three seeds, the mean, and the
  warm-up reference.
- `figures/confirmatory_challenge.png` and `.pdf`: frozen 12-step challenge
  accuracy for the same four conditions, seeds, means, and warm-up reference.
- `figures/confirmatory_recovery.png` and `.pdf`: early planted-error carried rate
  and genuine-correction rate for the evaluated confirmatory models.
- `figures/confirmatory_gsm8k.png` and `.pdf`: GSM8K exact match. **Regenerate
  before submission:** this figure was drawn from the answer-line-only scores; the
  corrected numbers are in section 7.4. `results/merged/gsm8k_paired.json` and
  `results/merged/gsm8k_nikitha_holm.json` are also from the old scorer.
- `results/report/fig_challenge_finishing.png` and `.pdf`: challenge finishing rate
  and accuracy among finished answers, per seed.
- `figures/confirmatory_learning.png` and `.pdf`: development accuracy versus GRPO
  update, averaged across the three seeds of each main condition.

Rollouts-to-target from the saved development evaluations are in
`results/rollouts_to_target.json` and `results/rollouts_to_target.md`.

## 8. Limitations

The controlled generator covers arithmetic chains rather than the full distribution of
mathematical reasoning. GSM8K provides only outcome labels. The 0.5B model and
top-layer-only training limit capacity and differ from full-model DeepSeekMath
training. Three seeds quantify some optimization variance but are still a small
sample. Exact symbolic verification may not capture semantically valid free-form
reasoning. Finally, process-visible text is not guaranteed to be a faithful account of
the model's internal computation.

Runs were split across hardware. R0 seed 0 and all R2 runs used a Colab CUDA GPU with
PyTorch 2.14.1 and transformers 4.57.3; R0 seeds 1–2, all R3-local runs, and R4 used
an Apple MPS GPU with PyTorch 2.15.0 and transformers 4.57.0. Configurations, warm-up
checkpoint (SHA-256 verified), and data splits are identical, and the update-0
development accuracy matches exactly (57.0%), but floating-point differences make
trajectories diverge, and R3-local was trained only on MPS. Because R0 has seeds on
both platforms (CUDA seed 0 at 67.6% and MPS seeds at 63.8% and 64.8%), we cannot fully
separate a platform effect from seed variation in the R3-local versus R0 comparison.

The 320-token generation budget truncates many 12-step answers, so challenge accuracy
partly measures length control; section 7.3 therefore also reports accuracy among
finished answers. R4 has a single seed.

## 9. Reproducibility

Each run saves:

- complete CLI configuration;
- package, platform, git-commit, and dirty-tree manifest;
- split seeds, IDs, SHA-256 fingerprints, and overlap counts;
- every training rollout and reward;
- every development, test, and challenge prediction;
- final checkpoint and aggregate logs.

The test suite covers task generation, verification, rewards, token credit, GRPO
objective terms, injection prefixes, benchmark answer parsing, and statistical routines.
`scripts/report_tables.py` regenerates the per-condition, finishing, and paired tables
from saved predictions without any model (`results/report/`), and
`scripts/rescore_gsm8k.py` recomputes GSM8K scores from saved completions.

## References

[1] Wang et al. Math-Shepherd. ACL 2024.  
[2] Setlur et al. Rewarding Progress. ICLR 2025.  
[3] Shao et al. DeepSeekMath. 2024.  
[4] Save the Good Prefix. Findings of ACL 2026.  
[5] Beyond the First Error. Findings of EMNLP 2025.  
[6] Sullivan et al. GRPO is Secretly a Process Reward Model. ICML 2026.  
[7] Reward Granularity in Reinforcement Learning with Verifiable Rewards. 2026.  
[8] Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021.

Full links and approved supplementary sources are maintained in `REFERENCES.md`.
