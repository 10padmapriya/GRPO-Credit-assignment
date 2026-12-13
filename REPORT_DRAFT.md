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
whether effects transfer beyond the training distribution. **PENDING RUN:** insert
three-seed confirmatory estimates, paired confidence intervals, and benchmark results.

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
equation-verified correction. These observations motivated, but do not answer, the
confirmatory study.

### 7.2 Confirmatory controlled arithmetic

**PENDING RUN:** populate from `runs/confirmatory/*/log.jsonl`,
`eval_predictions.jsonl`, and paired-analysis outputs.

Required claims:

- Compare R2-scalar with R2-local before attributing gains to token-local assignment.
- Compare every condition across at least three training seeds.
- Describe R2/R3 differences as trends unless paired intervals and seed variation
  support a stable effect.

### 7.3 Length challenge

**PENDING RUN:** report 12-step frozen-challenge results. Improvement here supports
length transfer within synthetic arithmetic, not general mathematical reasoning.

### 7.4 GSM8K

**PENDING RUN:** report exact match, parse rate, paired differences, confidence
intervals, and McNemar tests on the official test split.

Improvement on GSM8K would provide evidence of transfer to arithmetic word problems.
It would still not establish broad improvement across algebra, geometry, and theorem
proving.

### 7.5 Explicit recovery training

**PENDING OPTIONAL RUN:** compare R4/E5 with the non-recovery-trained policies under
the frozen planted-error evaluation. Claim learned recovery only if genuine-correction
rates increase without unacceptable clean-test degradation.

## 8. Limitations

The controlled generator covers arithmetic chains rather than the full distribution of
mathematical reasoning. GSM8K provides only outcome labels. The 0.5B model and
top-layer-only training limit capacity and differ from full-model DeepSeekMath
training. Three seeds quantify some optimization variance but are still a small
sample. Exact symbolic verification may not capture semantically valid free-form
reasoning. Finally, process-visible text is not guaranteed to be a faithful account of
the model's internal computation.

## 9. Reproducibility

Each run saves:

- complete CLI configuration;
- package, platform, git-commit, and dirty-tree manifest;
- split seeds, IDs, SHA-256 fingerprints, and overlap counts;
- every training rollout and reward;
- every development, test, and challenge prediction;
- final checkpoint and aggregate logs.

The test suite covers task generation, verification, rewards, token credit, GRPO
objective terms, injection prefixes, and statistical routines.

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
