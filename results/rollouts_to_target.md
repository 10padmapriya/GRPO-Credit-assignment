# Rollouts to target

Computed from saved confirmatory development evaluations in `runs/confirmatory/*/log.jsonl`.
No new training or evaluation was run.

Each GRPO update samples 8 problems with 8 rollouts, so one update is 64 sampled completions.
Targets are 0.60 and 0.65 development accuracy. The first saved eval at updates
0, 20, 40, 60, 80, and 100 that meets or exceeds the target is reported.
A later drop below the target does not erase an earlier crossing.

Warm-up development accuracy is 0.570. It never reaches 0.60 or 0.65.

| Condition | Target | Mean first update | Mean rollouts | Mean dev at first | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|---|---|---|
| R0 | 0.60 | 40 | 2560 | 0.620 | u20 (1280 rollouts, 0.600) | u40 (2560 rollouts, 0.600) | u40 (2560 rollouts, 0.625) |
| R0 | 0.65 | 80 | 5120 | 0.653 | u60 (3840 rollouts, 0.650) | never reached | u80 (5120 rollouts, 0.650) |
| R2-scalar | 0.60 | 40 | 2560 | 0.623 | u40 (2560 rollouts, 0.610) | u40 (2560 rollouts, 0.615) | u20 (1280 rollouts, 0.600) |
| R2-scalar | 0.65 | never reached | never reached | never reached | u100 (6400 rollouts, 0.660) | u80 (5120 rollouts, 0.655) | never reached |
| R2-local | 0.60 | 60 | 3840 | 0.627 | u40 (2560 rollouts, 0.615) | u60 (3840 rollouts, 0.610) | u20 (1280 rollouts, 0.610) |
| R2-local | 0.65 | 100 | 6400 | 0.652 | u80 (5120 rollouts, 0.665) | never reached | u80 (5120 rollouts, 0.660) |
| R3-local | 0.60 | 40 | 2560 | 0.605 | u40 (2560 rollouts, 0.605) | u60 (3840 rollouts, 0.615) | u40 (2560 rollouts, 0.640) |
| R3-local | 0.65 | 100 | 6400 | 0.657 | u60 (3840 rollouts, 0.650) | never reached | u80 (5120 rollouts, 0.650) |

Notes:
- R2-scalar mean development accuracy never reaches 0.65. The highest seed-mean value is 0.645 at update 80.
- R0 seed 1, R2-scalar seed 2, R2-local seed 1, and R3-local seed 1 never reach 0.65 on the saved development evals.
- R0 mean development accuracy first reaches 0.65 at update 80, then falls to 0.6467 at update 100.
