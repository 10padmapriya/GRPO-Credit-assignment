# Improving Credit Assignment in Long-Horizon GRPO Reasoning

> Working report draft. Bracketed fields and sections marked **PENDING RUN** must be
> replaced from generated artifacts before submission. Historical exploratory results
> are separated from confirmatory results.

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
whether effects transfer beyond the training distribution. Over three seeds, every
condition improves on the warm-up checkpoint (60.2% test accuracy), but the credit rules
are hard to separate: R0, R2-scalar, and R2-local reach 65.4%, 65.2%, and 64.9%, and
R3-local reaches 67.9%, significantly above R0 in only one of three paired seeds. On
12-step chains R3-local scores 32.2% versus 23.5% for R0, yet among answers that finish
within the token budget all conditions are about 37% accurate, so the gain reflects
length control rather than better reasoning. No condition learns genuine,
equation-verified error correction; training increases faithful propagation of planted
errors, most of all under R3-local, and explicit recovery training (R4) produces only
false corrections while lowering test accuracy to 47.6%. GSM8K accuracy (about 40–43%)
does not change with training.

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
p = 0.043 and 0.001). These observations motivated, but do not answer, the confirmatory
study; section 7.2 tests whether the trade-off replicates.

### 7.2 Confirmatory controlled arithmetic

All numbers in sections 7.2–7.5 are generated by `scripts/report_tables.py`
(`results/report/report_tables.md`) and drawn by `scripts/report_figures.py`. Every
condition starts from the same warm-up checkpoint (development 57.0%, test 60.2%) and
trains for 100 updates with seeds 0–2.

| Condition | Test accuracy, mean ± SD (seeds 0 / 1 / 2) | 12-step challenge | Challenge answers finished | Challenge accuracy if finished |
|---|---:|---:|---:|---:|
| Warm-up | 60.2 | 24.0 | 75.5 | 31.8 |
| R0 | 65.4 ± 2.0 (67.6 / 63.8 / 64.8) | 23.5 ± 5.2 | 63.0 ± 14.1 | 37.3 ± 1.7 |
| R2-scalar | 65.2 ± 0.9 (65.6 / 65.8 / 64.2) | 23.7 ± 4.2 | 65.0 ± 16.4 | 37.0 ± 5.2 |
| R2-local | 64.9 ± 2.1 (64.8 / 62.8 / 67.0) | 27.7 ± 3.5 | 72.5 ± 13.6 | 38.6 ± 4.2 |
| R3-local | 67.9 ± 1.3 (67.6 / 69.4 / 66.8) | 32.2 ± 0.3 | 87.8 ± 1.6 | 36.6 ± 0.6 |
| R4 (one seed) | 47.6 | 20.0 | 81.0 | 24.7 |

![Test and challenge accuracy by condition](results/report/fig_accuracy_by_condition.png)

Every GRPO condition except R4 improves test accuracy by 4.7–7.7 points over the
warm-up. The three seed means of R0, R2-scalar, and R2-local lie within 0.5 points of
each other. Paired comparisons on the 500 identical test problems confirm this:

| Comparison (test) | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| R2-scalar − R0 | −2.0 (−5.8, +1.8), p = 0.36 | +2.0 (−2.2, +6.2), p = 0.40 | −0.6 (−4.2, +2.8), p = 0.82 |
| R2-local − R0 | −2.8 (−6.2, +0.6), p = 0.14 | −1.0 (−5.4, +3.2), p = 0.71 | +2.2 (−1.0, +5.4), p = 0.24 |
| R2-local − R2-scalar | −0.8 (−4.6, +3.0), p = 0.76 | −3.0 (−6.2, +0.2), p = 0.09 | +2.8 (−0.6, +6.2), p = 0.13 |
| R3-local − R0 | 0.0 (−3.6, +3.8), p = 1.00 | +5.6 (+1.8, +9.6), p = 0.007 | +2.0 (−1.2, +5.2), p = 0.28 |
| R3-local − R2-local | +2.8 (−1.0, +6.6), p = 0.16 | +6.6 (+2.8, +10.6), p = 0.001 | −0.2 (−3.6, +3.2), p = 1.00 |

Differences are percentage points with paired-bootstrap 95% intervals and exact McNemar
p-values. Absolute-state step reward does not improve on outcome-only GRPO at this
scale, whether it is broadcast as one scalar or assigned to each step's tokens, so the
locality comparison (R2-local versus R2-scalar) shows no consistent effect. R3-local has
the highest mean in every summary and the smallest seed variance, but its advantage is
significant in only one of three seeds against either R0 or R2-local. We therefore
report it as a trend, not an established effect.

Step-level diagnostics on the test set (means over seeds):

| Condition | Modulo step correct | Easy steps correct | Steps with a new error | Steps propagating an error | First error at modulo | First error after modulo |
|---|---:|---:|---:|---:|---:|---:|
| Warm-up | 72.4 | – | 9.1 | 19.1 | – | – |
| R0 | 76.3 | 76.2 | 6.8 | 16.9 | 23.3 | 11.9 |
| R2-scalar | 77.3 | 76.7 | 7.2 | 16.0 | 22.6 | 13.1 |
| R2-local | 77.5 | 76.7 | 7.6 | 15.6 | 22.5 | 13.9 |
| R3-local | 78.0 | 78.1 | 5.5 | 16.5 | 22.0 | 10.5 |
| R4 | 53.2 | 59.4 | 13.5 | 27.9 | 46.0 | 9.8 |

The hard modulo step improves by a similar 4–6 points (72.4% to 76.3–78.0%) under every condition, so there is
no evidence that step-level credit helps most where the task is hardest. R3-local makes
the fewest new errors per step (5.5% versus 6.8% for R0). The exploratory trade-off
(more first errors at the modulo step under step rewards) does not replicate: under the
confirmatory optimizer the share of first errors at the modulo step is 22.0–23.3% for all
four conditions.

### 7.3 Length challenge

On the frozen 12-step challenge set, R3-local scores 32.2% (all three seeds 32.0–32.5%)
versus 23.5% for R0, 23.7% for R2-scalar, and 27.7% for R2-local; R0 and R2-scalar do
not beat the warm-up (24.0%). Paired R3-local − R0 differences are +11.5 (+5.5, +17.5;
p = 0.0003), +11.5 (+5.5, +17.5; p = 0.0004), and +3.0 points (−2.5, +8.5; p = 0.38).

This gain is almost entirely a length-control effect. Under the 320-token budget,
R3-local finishes 86–89% of challenge answers, whereas the other conditions finish
50–83% with large seed-to-seed variation. Among finished answers, accuracy is
indistinguishable across conditions (36.6–38.6% means), and the R0 seed that finished
most often (seed 2, 79%) also scored highest (29.5%).

![Finishing rate and accuracy among finished challenge answers](results/report/fig_challenge_finishing.png)

The longer-chain evidence therefore supports a narrower claim than length transfer:
transition-consistency credit made the model's step-by-step output more compact and
reliably terminated on chains longer than those seen in training, while the accuracy of
completed reasoning did not change. All trained conditions do improve accuracy among
finished answers over the warm-up (31.8%).

### 7.4 GSM8K

We evaluate the warm-up checkpoint and the R0 (seeds 1–2), R3-local (seeds 0–2), and R4
checkpoints on the full official GSM8K test split (1,319 problems; greedy decoding,
512-token budget, batch 32).

| Model | Warm-up | R0 s1 | R0 s2 | R3-local s0 | R3-local s1 | R3-local s2 | R4 s0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accuracy (%) | 41.3 | 39.8 | 41.5 | 43.0 | 42.2 | 41.6 | 40.7 |
| Answer parsed (%) | 88.9 | 87.8 | 87.8 | 89.1 | 88.9 | 87.0 | 84.6 |

Each estimate has a 95% bootstrap interval of about ±2.6 points, and no trained
checkpoint differs significantly from the warm-up in a paired McNemar test (all
p ≥ 0.11). Training on synthetic arithmetic chains therefore neither helps nor hurts
arithmetic word problems.

The answer parser was corrected before these numbers were computed. Qwen2.5-Instruct
usually ends GSM8K solutions with `\boxed{n}` despite the prompt's request for an
`Answer:` line, and the first scorer read only `Answer:` lines, which left 55% of
completions unparsed and reported 14–18% accuracy. `predicted_answer` now falls back to
the last numeric `\boxed{}` when no `Answer:` line exists, and
`scripts/rescore_gsm8k.py` re-scored the saved completions without regenerating them
(original scores are kept as `*_answer_line_only.*`). **PENDING:** GSM8K for R0 seed 0
and the R2 checkpoints, scored with the corrected parser.

### 7.5 Explicit recovery training and planted errors

The frozen planted-error evaluation (200 test-seed problems; a wrong state planted at step
1, 4, or 7) classifies each continuation as propagated to the end, genuinely corrected
(a valid, complete equation returns to the true state), or falsely corrected (the value
changes but the written equation is invalid or miscopied).

| Model | Early: genuine | Early: false | Early: propagated | Middle: propagated | Late: propagated |
|---|---:|---:|---:|---:|---:|
| Warm-up | 1.0 | 5.0 | 39.5 | 79.0 | 96.5 |
| R0 (seeds 1–2) | 1.5 | 3.5–4.0 | 41.0–43.5 | 78.5–81.5 | 90.0–94.5 |
| R3-local (seeds 0–2) | 0.0 | 2.0–3.5 | 49.0–51.5 | 82.5–85.5 | 95.5–96.0 |
| R4 (seed 0) | 0.0 | 14.5 | 25.0 | 77.0 | 91.5 |

![Planted-error outcomes](results/report/fig_planted_errors.png)

No model genuinely corrects a planted error at the middle or late position (at most
0.5%), and early genuine correction never exceeds 1.5%. R3-local propagates planted
errors most faithfully, as its consistency reward predicts. R4, trained with every
rollout starting from a planted error, changes the value after an early error far more
often (14.5%) but every such change is a false correction, and its clean-test accuracy
falls to 47.6% (development accuracy declines from 57.0% to about 46% by update 80).
Because the policy almost never recovers, most R4 groups receive identical rewards: in
21 of the first 42 updates no group was informative. By the criterion set in advance,
R4 does not demonstrate learned recovery. **PENDING:** planted-error results for R0
seed 0 and the R2 checkpoints.

### 7.6 Answers to the research question

- **Reward information versus locality.** Absolute-state step reward (R2) does not beat
  outcome-only GRPO at this scale, and assigning it to each step's tokens (R2-local)
  instead of broadcasting it (R2-scalar) makes no consistent difference.
- **Absolute correctness versus consistency.** Transition-consistency credit (R3-local)
  gives the highest and most stable accuracy and the fewest new step errors, but its
  test-set advantage is significant in only one of three seeds, and its 12-step gain
  comes from finishing answers rather than from more accurate reasoning.
- **Behaviour after an error.** All training increases faithful propagation of planted
  errors, R3-local most; none produces equation-verified correction, and training
  directly from planted errors (R4) yields only false corrections.
- **Transfer.** No condition changes GSM8K accuracy.

At this scale, outcome-only GRPO already captures most of what exact step-level
credit offers on the training distribution, consistent with the view that group-relative
outcome credit carries implicit process information [6].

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
partly measures length control; we therefore also report accuracy among finished
answers. R4 has a single seed. Planted-error and GSM8K evaluations currently cover the
warm-up, R0 seeds 1–2, R3-local, and R4 only.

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
Every confirmatory number and figure in section 7 is regenerated from the saved
predictions, without any model, by `scripts/report_tables.py` and
`scripts/report_figures.py`; GSM8K scores are recomputed from saved completions by
`scripts/rescore_gsm8k.py`.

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
