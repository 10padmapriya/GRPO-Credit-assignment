# Teammate handover: R0 seeds 1–2, R3 seeds 0–2, and R4 seed 0

This document is the full setup for the second half of the confirmatory GRPO
credit-assignment experiment. Follow it exactly. Do not start from the finished R0
model, and do not wait for the other teammate’s R2 runs.

The other person is training all R2-scalar and R2-local seeds. Your jobs and theirs
are independent. Every training run starts from the same warm-up checkpoint.

## 1. What you should receive

Clone the shared repo, then add the warm-up checkpoint. A git clone does **not**
include the warm-up weights.

```bash
git clone https://github.com/10padmapriya/GRPO-Credit-assignment.git
cd GRPO-Credit-assignment
```

Work in this cloned `GRPO-Credit-assignment` directory. Later training code and
confirmatory files are on that original repo.

You need the code plus the shared starting weights:

| Path | Why it is required |
|---|---|
| project source (`grpo_credit/`, `scripts/`, `tests/`, `requirements-repro.txt`) | training and evaluation code |
| `checkpoints/warmup-self-colab-800/` | shared starting weights for every condition |
| `data/warmup/self.jsonl` | 800 fully correct warm-up examples; keep with the checkpoint |
| `runs/confirmatory/r0_seed0/config.json` | reference copy of the finished R0 seed-0 settings |
| this file | exact commands and return checklist |

The warm-up weights are about 1 GB and are **not** stored in git. After cloning
`GRPO-Credit-assignment`, you must also receive and extract
`warmup-handover.tar.gz` into the cloned repo root before training:

```bash
tar -xzf warmup-handover.tar.gz
```

If you do not have the tarball, copy `checkpoints/warmup-self-colab-800/` and
`data/warmup/self.jsonl` into the `GRPO-Credit-assignment` repo root instead.
Do not start training until
`checkpoints/warmup-self-colab-800/model.safetensors` is present in that repo
root.

Start every assigned run from `checkpoints/warmup-self-colab-800`. Do **not**
start from these:

- `checkpoints/warmup-self/`
- `checkpoints/warmup-self-v2/`
- the finished R0 model: `runs/confirmatory/r0_seed0/model/`
- any `runs/main_*`, `runs/pilot_*`, or `runs/smoke_*` checkpoint

### Checkpoint integrity check

From the project root:

```bash
python - <<'PY'
import hashlib
from pathlib import Path
p = Path("checkpoints/warmup-self-colab-800/model.safetensors")
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(chunk)
print(p, p.stat().st_size, h.hexdigest())
assert p.stat().st_size == 988097824
assert h.hexdigest() == "a5b07e577f549c3b87b3e22a73fdaa669f6ba45790d1d03b3c639a1d1898bf1c"
print("WARMUP_OK")
PY
```

If that hash does not match, stop and ask for the checkpoint again. A different
warm-up would make the comparison invalid.

## 2. Machine and environment

Use one CUDA GPU with at least 16 GB memory. The finished R0 seed-0 run used a
Colab T4, `device=cuda`, and float32. A T4, L4, or A100 is fine. Keep the same
software settings even if the GPU is faster.

Python 3.10 or newer. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-repro.txt
pip install -e .
python -m pytest -q
```

Expected test result: all tests pass.

Confirm CUDA before training:

```bash
python - <<'PY'
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
assert torch.cuda.is_available()
PY
```

The trainer loads Qwen2.5-0.5B-Instruct from the local warm-up folder. The first
run may still need network access for package installs and, later, for GSM8K.

## 3. Shared training settings

These flags match the finished confirmatory R0 seed-0 run. Use them on every job.
The trainer defaults are **not** the confirmatory defaults: default `--lr` is
`2e-6` and default `--generation-batch` is `1`. Override both.

```text
--model checkpoints/warmup-self-colab-800
--algorithm grpo
--clip-eps 0.2
--policy-epochs 2
--kl-beta 0.04
--ref-dtype float32
--lr 3e-06
--updates 100
--problems 8
--group 8
--train-top-layers 8
--micro-batch 4
--generation-batch 8
--max-new-tokens 320
--eval-every 20
--eval-n 200
--test-n 500
--challenge-n 200
--challenge-steps 12
--eval-batch 32
--n-steps 8
--hard-op mod
--hard-pos early
--max-operand 20
--device cuda
```

Task: `n8-mod@early-op20`. Training problems are generated from seed `1000 + --seed`.
Development, test, and challenge splits stay frozen:

- dev seed `424242`, 200 examples
- test seed `515151`, 500 examples
- challenge seed `626262`, 200 examples, 12 steps

Each 100-update run is about 2.4 hours on a T4 if the process stays alive. Training
already writes development curves plus the frozen test and challenge evaluations.

## 4. Your assigned runs

Run these six jobs. Order can change. R4 does not depend on R3 or on the other
person’s R2 models.

| Order suggestion | Condition | Output directory |
|---|---|---|
| 1 | R3-local seed 0 | `runs/confirmatory/r3_local_seed0` |
| 2 | R3-local seed 1 | `runs/confirmatory/r3_local_seed1` |
| 3 | R3-local seed 2 | `runs/confirmatory/r3_local_seed2` |
| 4 | R0 seed 1 | `runs/confirmatory/r0_seed1` |
| 5 | R0 seed 2 | `runs/confirmatory/r0_seed2` |
| 6 | R4 recovery seed 0 | `runs/confirmatory/r4_recovery_seed0` |

You can instead start with R4 if you want that result first. R4 uses the same
warm-up checkpoint and `--injection-fraction 1`.

### One-command launch

```bash
bash scripts/teammate_train.sh
```

That script checks the warm-up hash, then runs the six jobs in the table order and
skips a job whose `model/config.json` already exists.

### Exact commands, if you launch jobs one at a time

R3 seed 0:

```bash
python scripts/train_grpo.py \
  --model checkpoints/warmup-self-colab-800 \
  --reward R3 --credit-assignment local \
  --algorithm grpo --clip-eps 0.2 --policy-epochs 2 --kl-beta 0.04 \
  --ref-dtype float32 --lr 3e-06 --updates 100 --problems 8 --group 8 \
  --train-top-layers 8 --micro-batch 4 --generation-batch 8 \
  --max-new-tokens 320 --eval-every 20 --eval-n 200 --test-n 500 \
  --challenge-n 200 --challenge-steps 12 --eval-batch 32 \
  --n-steps 8 --hard-op mod --hard-pos early --max-operand 20 \
  --seed 0 --device cuda \
  --out runs/confirmatory/r3_local_seed0
```

R3 seed 1 and seed 2: same command, with `--seed 1` or `--seed 2` and the matching
`--out` folder.

R0 seed 1:

```bash
python scripts/train_grpo.py \
  --model checkpoints/warmup-self-colab-800 \
  --reward R0 --credit-assignment local \
  --algorithm grpo --clip-eps 0.2 --policy-epochs 2 --kl-beta 0.04 \
  --ref-dtype float32 --lr 3e-06 --updates 100 --problems 8 --group 8 \
  --train-top-layers 8 --micro-batch 4 --generation-batch 8 \
  --max-new-tokens 320 --eval-every 20 --eval-n 200 --test-n 500 \
  --challenge-n 200 --challenge-steps 12 --eval-batch 32 \
  --n-steps 8 --hard-op mod --hard-pos early --max-operand 20 \
  --seed 1 --device cuda \
  --out runs/confirmatory/r0_seed1
```

R0 seed 2: same command, with `--seed 2` and `--out runs/confirmatory/r0_seed2`.

R4 seed 0:

```bash
python scripts/train_grpo.py \
  --model checkpoints/warmup-self-colab-800 \
  --reward R4 --credit-assignment local \
  --injection-fraction 1 \
  --algorithm grpo --clip-eps 0.2 --policy-epochs 2 --kl-beta 0.04 \
  --ref-dtype float32 --lr 3e-06 --updates 100 --problems 8 --group 8 \
  --train-top-layers 8 --micro-batch 4 --generation-batch 8 \
  --max-new-tokens 320 --eval-every 20 --eval-n 200 --test-n 500 \
  --challenge-n 200 --challenge-steps 12 --eval-batch 32 \
  --n-steps 8 --hard-op mod --hard-pos early --max-operand 20 \
  --seed 0 --device cuda \
  --out runs/confirmatory/r4_recovery_seed0
```

Do not pass `--algorithm legacy`. Do not change group size, learning rate, update
count, or the starting checkpoint.

## 5. How to tell a run finished correctly

A completed run directory must contain:

- `model/model.safetensors`
- `model/config.json`
- `log.jsonl`
- `eval_predictions.jsonl`
- `config.json`
- `manifest.json`
- `split_manifest.json`
- `samples.jsonl`

The training log should end with lines like:

```text
[test u100] ...
[challenge u100] ...
done in ... min; model in runs/confirmatory/<run_name>/model
```

`config.json` for that run should show `algorithm: grpo`, `updates: 100`,
`lr: 3e-06`, `kl_beta: 0.04`, `policy_epochs: 2`, and
`model: checkpoints/warmup-self-colab-800`.

## 6. If a run dies

The current trainer does not resume from update 37 or any other mid-run point.
If a job stops before `model/config.json` exists, delete or rename the incomplete
output folder and restart that same condition from the warm-up checkpoint.

Keep the GPU process alive. On Colab, a dropped CLI connection can kill a session
and erase unsaved VM files. Copy each finished run off the machine immediately.

## 7. Evaluation you can run without the other teammate

Training already writes test and challenge predictions. After your models exist,
you can also run planted-error evaluation and GSM8K on **your** checkpoints only.

Planted-error / recovery test:

```bash
python scripts/recovery_test.py \
  --models \
    base=checkpoints/warmup-self-colab-800 \
    R3_seed0=runs/confirmatory/r3_local_seed0/model \
    R3_seed1=runs/confirmatory/r3_local_seed1/model \
    R3_seed2=runs/confirmatory/r3_local_seed2/model \
    R0_seed1=runs/confirmatory/r0_seed1/model \
    R0_seed2=runs/confirmatory/r0_seed2/model \
    R4_seed0=runs/confirmatory/r4_recovery_seed0/model \
  --dataset-seed 515151 --n 200 --device cuda \
  --out results/recovery_teammate
```

GSM8K:

```bash
python scripts/evaluate_gsm8k.py \
  --models \
    base=checkpoints/warmup-self-colab-800 \
    R3_seed0=runs/confirmatory/r3_local_seed0/model \
    R3_seed1=runs/confirmatory/r3_local_seed1/model \
    R3_seed2=runs/confirmatory/r3_local_seed2/model \
    R0_seed1=runs/confirmatory/r0_seed1/model \
    R0_seed2=runs/confirmatory/r0_seed2/model \
    R4_seed0=runs/confirmatory/r4_recovery_seed0/model \
  --device cuda --out results/gsm8k_teammate
```

If a model is not finished yet, omit that `name=path` pair and rerun later. These
evals do not need the R2 checkpoints.

Paired comparisons across R0/R2/R3/R4 happen after both people return their files.
You do not need to wait for that merge before training or before evaluating your
own models.

## 8. What to send back

After each finished run, send the whole output directory, including the model.
Minimum files:

- `runs/confirmatory/r3_local_seed0/`
- `runs/confirmatory/r3_local_seed1/`
- `runs/confirmatory/r3_local_seed2/`
- `runs/confirmatory/r0_seed1/`
- `runs/confirmatory/r0_seed2/`
- `runs/confirmatory/r4_recovery_seed0/`

Also send, if you ran them:

- `results/recovery_teammate/`
- `results/gsm8k_teammate/`

Send each run as soon as it finishes. Do not keep the only copy on a temporary
GPU machine.

GitHub will reject the ~1.2 GB trained model files. If you have write access,
push logs, configs, and predictions from each finished run, and send the
`model/` folders separately. Pushing requires write access on
`10padmapriya/GRPO-Credit-assignment`. Send files by another path if you do not
have that access.

## 9. Do not do these things

- Do not start any run from `runs/confirmatory/r0_seed0/model`.
- Do not start from `checkpoints/warmup-self`, `checkpoints/warmup-self-v2`,
  any `runs/main_*` checkpoint, or the R0 model.
- Do not rerun warm-up unless the given checkpoint hash fails.
- Do not train R2. That is the other person’s half.
- Do not change seeds, split sizes, or hyperparameters to make a run faster.
- Do not report R4 as successful recovery training until the planted-error
  evaluation shows verified correction.

## 10. Quick start

```bash
git clone https://github.com/10padmapriya/GRPO-Credit-assignment.git
cd GRPO-Credit-assignment
tar -xzf warmup-handover.tar.gz
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-repro.txt
pip install -e .
python -m pytest -q
bash scripts/teammate_train.sh
```

The clone step does not include the warm-up weights. Put
`warmup-handover.tar.gz` next to or inside `GRPO-Credit-assignment` before
extracting, or copy `checkpoints/warmup-self-colab-800/` and
`data/warmup/self.jsonl` into the `GRPO-Credit-assignment` repo root before
training. Start from `checkpoints/warmup-self-colab-800` only.
