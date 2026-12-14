# Problem-type analysis from frozen predictions

This analysis uses only saved `eval_predictions.jsonl` rows. No model was re-evaluated. Trained runs use the final checkpoint (`update == 100`). Warm-up uses `runs/confirmatory/warmup_baseline`. Every condition is scored on the same problem IDs within a split.

Question: which problems need localized rewards, and what does outcome-only training miss?

## What the traces can label

Available from the saved rows and `problem_json`:

- final-answer correctness, finished/unfinished, first absolute error, hard-step (modulo) correctness
- warmup solved vs failed
- warmup early hard-step failure: modulo at step 2 is wrong
- warmup later mistake: hard step is correct and `first_error` is after step 2
- chain length, modulus argument, start value, multiply count

Unavailable, and not invented:

- a late hard-step contrast, because every frozen test and challenge problem places the single modulo at step 2
- easy chains with no hard step
- token-level credit traces and planted-error recovery labels

Test: 500 problems, 8 steps. Warm-up solves 301 and fails 199. Of the failures, 135 first fail at the hard step 2, 6 at steps 3–4, and 58 at steps 5–8. Hard-step failures total 138, including 3 that still reach the right answer.

Challenge: 200 problems, 12 steps. Warm-up solves 48 and fails 152. Failures: 67 at hard step 2, 4 at steps 3–4, 29 at steps 5–8, 43 at steps 9+, and 9 unfinished with no step error. Warm-up leaves 49 challenge traces unfinished.

## Overall accuracy

| Condition | Test seeds | Test mean | Challenge seeds | Challenge mean |
|---|---|---:|---|---:|
| Warm-up | 60.2 | 60.2 | 24.0 | 24.0 |
| R0 | 67.6, 63.8, 64.8 | 65.4 | 20.5, 20.5, 29.5 | 23.5 |
| R2-scalar | 65.6, 65.8, 64.2 | 65.2 | 21.5, 28.5, 21.0 | 23.7 |
| R2-local | 64.8, 62.8, 67.0 | 64.9 | 28.0, 24.0, 31.0 | 27.7 |
| R3-local | 67.6, 69.4, 66.8 | 67.9 | 32.0, 32.0, 32.5 | 32.2 |
| R4 seed 0 | 47.6 | 47.6 | 20.0 | 20.0 |

Test hard-step accuracy: warm-up 72.4%; R0 76.3%; R2-scalar 77.3%; R2-local 77.5%; R3-local 78.0%. Challenge hard-step accuracy: warm-up 66.5%; R0 74.3%; R2-scalar 73.5%; R2-local 74.2%; R3-local 73.7%. Challenge finished rate: warm-up 75.5%; R0 63.0%; R2-scalar 65.0%; R2-local 72.5%; R3-local 87.8%.

## Seed-level and mean differences

Positive means the left condition is more accurate.

Test mean differences: R2-scalar − R0 = −0.2 points (seeds −2.0, +2.0, −0.6); R2-local − R0 = −0.5 (−2.8, −1.0, +2.2); R3-local − R0 = +2.5 (0.0, +5.6, +2.0); R2-local − R2-scalar = −0.3 (−0.8, −3.0, +2.8); R3-local − R2-local = +3.1 (+2.8, +6.6, −0.2); R3-local − R2-scalar = +2.7 (+2.0, +3.6, +2.6).

Challenge mean differences: R2-scalar − R0 = +0.2 (+1.0, +8.0, −8.5); R2-local − R0 = +4.2 (+7.5, +3.5, +1.5); R3-local − R0 = +8.7 (+11.5, +11.5, +3.0); R2-local − R2-scalar = +4.0 (+6.5, −4.5, +10.0); R3-local − R2-local = +4.5 (+4.0, +8.0, +1.5); R3-local − R2-scalar = +8.5 (+10.5, +3.5, +11.5).

## Accuracy by warmup problem type

Test mean accuracy:

| Group | n | Warm-up | R0 | R2-scalar | R2-local | R3-local |
|---|---:|---:|---:|---:|---:|---:|
| Warm-up solved | 301 | 100.0 | 85.3 | 86.8 | 87.3 | 89.6 |
| Warm-up failed | 199 | 0.0 | 35.3 | 32.5 | 31.0 | 35.2 |
| Early hard-step fail | 138 | 2.2 | 30.4 | 27.8 | 28.0 | 28.5 |
| Later-mistake fail | 64 | 0.0 | 47.4 | 43.2 | 39.1 | 49.5 |
| Fail at hard step 2 | 135 | 0.0 | 29.6 | 27.4 | 27.2 | 28.4 |
| Fail at steps 5–8 | 58 | 0.0 | 44.3 | 39.7 | 36.8 | 47.7 |

Challenge mean accuracy:

| Group | n | Warm-up | R0 | R2-scalar | R2-local | R3-local |
|---|---:|---:|---:|---:|---:|---:|
| Warm-up solved | 48 | 100.0 | 66.0 | 66.0 | 74.3 | 79.2 |
| Warm-up failed | 152 | 0.0 | 10.1 | 10.3 | 12.9 | 17.3 |
| Early hard-step fail | 67 | 0.0 | 9.0 | 9.0 | 10.9 | 10.9 |
| Later-mistake fail | 76 | 0.0 | 12.3 | 12.3 | 15.4 | 20.2 |
| Warm-up unfinished | 49 | 0.0 | 7.5 | 8.2 | 10.9 | 23.8 |
| Fail at steps 9+ | 43 | 0.0 | 14.7 | 14.0 | 16.3 | 20.2 |
| Unfinished, no step error | 9 | 0.0 | 0.0 | 3.7 | 7.4 | 40.7 |

Other available generator features move accuracy in the expected direction, but they do not create a separate locality effect on the test set. Test accuracy falls as the modulus grows: warm-up 69.4 / 53.6 / 35.2 for modulus 3–7 / 8–13 / 14–20. On the large-modulus test bin (n=71), means are R0 35.2, R2-scalar 41.3, R2-local 35.2, R3-local 37.1.

## Warm-up recovery and loss

Test, mean over seeds:

- R0 recovers 35.3% of 199 warmup failures and loses 14.7% of 301 warmup successes (net +26.0 problems).
- R2-scalar recovers 32.5% and loses 13.2% (net +25.0).
- R2-local recovers 31.0% and loses 12.7% (net +23.3).
- R3-local recovers 35.2% and loses 10.4% (net +38.7).
- R4 seed 0 recovers 16.1% and loses 31.6% (net −63).

Of recovered test failures, about 51–60% are early hard-step failures and 40–49% are later mistakes, depending on the run. Test gains versus warm-up therefore come from both types. R0 and R3 recover early hard-step failures at similar rates; R3’s extra test accuracy is mostly better retention of warmup successes.

Challenge, mean over seeds:

- R0 recovers 10.1% of 152 warmup failures and loses 34.0% of 48 warmup successes (net −1.0).
- R2-scalar recovers 10.3% and loses 34.0% (net −0.7).
- R2-local recovers 12.9% and loses 25.7% (net +7.3).
- R3-local recovers 17.3% and loses 20.8% (net +16.3).
- R4 seed 0 recovers 7.2% and loses 39.6% (net −8).

Challenge recoveries lean toward later mistakes and unfinished traces, especially for R3. R0 seed 0 recovers 13 challenge failures: 6 early hard-step, 7 later-mistake, 4 unfinished. R3 seed 0 recovers 27: 9 early hard-step, 15 later-mistake, 12 unfinished.

## Do gains concentrate on the early hard step or a later mistake?

On the 8-step test set, every trained condition still fails most early-hard-step problems. Mean accuracy on the 138 warmup hard-step failures is 28–30% for R0, R2, and R3. R2-local does not beat R2-scalar or R0 on that group (R2-local − R0 = −2.4 points; R2-local − R2-scalar = +0.2). Later-mistake test failures are easier after training (R0 47.4%, R3 49.5%) than early-hard-step failures, but R2-local is weakest there (39.1%). Localized R2 is not the method that repairs either type on the in-distribution test set.

On the 12-step challenge set, hard-step accuracy is already high under outcome-only training, while answer accuracy stays low. The extra local-credit gains are larger on later mistakes, unfinished traces, and retained warmup successes than on the early modulo step. Mean early-hard-fail accuracy is 9.0% for R0 and 10.9% for both R2-local and R3-local. Mean later-mistake fail accuracy is 12.3% for R0, 15.4% for R2-local, and 20.2% for R3-local.

## Which problems need localized rewards?

In-distribution 8-step test problems do not show a need for token-local R2 credit. R2-local is slightly below R2-scalar and R0 on mean test accuracy, and the seed differences change sign. The remaining hard test problems are mostly early modulo failures, and outcome-only training already repairs as many of those as the local rules.

The problems that do benefit from localized rewards are the longer challenge chains, especially traces that warmup already solved, traces that fail after a correct hard step, and traces that never finish. R3-local is the most stable of these methods on the challenge split. R2-local helps on average relative to R2-scalar, but seed 1 reverses that comparison.

## What outcome-only training misses

On the test set, outcome-only R0 does not miss a large unique problem type. It raises accuracy, hard-step accuracy, and recovery of warmup failures. Its main test cost is losing 14.7% of warmup successes, similar to R2 and higher than R3.

On the challenge set, outcome-only training misses length transfer. R0 mean accuracy is 23.5%, below warmup 24.0%, even though hard-step accuracy rises from 66.5% to 74.3%. R0 finishes only 63.0% of challenge traces, recovers 10.1% of warmup failures, and loses 34.0% of warmup successes. It never solves the 9 challenge problems that warmup left unfinished with no readable step error. Those later-chain and unfinished problems are what outcome-only training leaves behind.

R4 seed 0 is reported only as a single available run. It reduces hard-step accuracy to 53.2% on test and 51.0% on challenge and is not evidence for localized recovery training.

Full per-seed rates, recovered and lost IDs, paired bootstrap intervals, and McNemar counts are in `results/problem_type_analysis.json`.
