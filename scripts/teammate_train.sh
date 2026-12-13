#!/usr/bin/env bash
# Train the teammate half of the confirmatory matrix from the shared warm-up.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python - <<'PY'
import hashlib
from pathlib import Path
p = Path("checkpoints/warmup-self-colab-800/model.safetensors")
if not p.exists():
    raise SystemExit(f"missing warm-up checkpoint: {p}")
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(chunk)
digest = h.hexdigest()
print(f"warmup {p} size={p.stat().st_size} sha256={digest}", flush=True)
if p.stat().st_size != 988097824 or digest != "a5b07e577f549c3b87b3e22a73fdaa669f6ba45790d1d03b3c639a1d1898bf1c":
    raise SystemExit("warm-up checkpoint hash mismatch; stop and replace the checkpoint")
print("WARMUP_OK", flush=True)
PY

COMMON=(
  scripts/train_grpo.py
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
)

run_one() {
  local reward="$1"
  local assignment="$2"
  local seed="$3"
  local out="$4"
  local injection="$5"
  if [[ -f "${out}/model/config.json" ]]; then
    echo "SKIP completed ${out}"
    return 0
  fi
  echo "START ${out}"
  python "${COMMON[@]}" \
    --reward "$reward" \
    --credit-assignment "$assignment" \
    --injection-fraction "$injection" \
    --seed "$seed" \
    --out "$out"
  echo "DONE ${out}"
}

run_one R3 local 0 runs/confirmatory/r3_local_seed0 0.0
run_one R3 local 1 runs/confirmatory/r3_local_seed1 0.0
run_one R3 local 2 runs/confirmatory/r3_local_seed2 0.0
run_one R0 local 1 runs/confirmatory/r0_seed1 0.0
run_one R0 local 2 runs/confirmatory/r0_seed2 0.0
run_one R4 local 0 runs/confirmatory/r4_recovery_seed0 1.0

echo "ALL_TEAMMATE_RUNS_DONE"
