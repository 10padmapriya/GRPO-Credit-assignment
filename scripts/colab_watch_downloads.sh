#!/usr/bin/env bash
# Poll Colab for packed condition artifacts and download them immediately.
set -euo pipefail
SESSION=${1:-grpo-nlp}
OUT=${2:-results/colab}
mkdir -p "$OUT"
COLAB="${HOME}/.local/bin/colab"
while true; do
  if ! "$COLAB" status -s "$SESSION" >/tmp/colab_status.txt 2>&1; then
    echo "$(date) session missing"; sleep 60; continue
  fi
  # list content root for packed tars via python
  names=$("$COLAB" exec -s "$SESSION" --timeout 60 <<'PY' 2>/dev/null | sed -n 's/^TAR //p' || true
from pathlib import Path
for p in sorted(Path('/content').glob('*_small.tar')):
    print('TAR', p.name, p.stat().st_size)
PY
)
  if [[ -n "${names}" ]]; then
    while read -r name size; do
      [[ -z "${name:-}" ]] && continue
      dest="$OUT/$name"
      if [[ ! -f "$dest" ]] || [[ $(stat -f%z "$dest" 2>/dev/null || echo 0) -lt ${size:-0} ]]; then
        echo "$(date) downloading $name ($size)"
        "$COLAB" download -s "$SESSION" "/content/$name" "$dest" || true
      fi
    done <<<"$(echo "$names" | awk '{print $1, $2}')"
  fi
  "$COLAB" download -s "$SESSION" /content/GRPO-Credit-assignment/matrix-seed0.log "$OUT/matrix-seed0.log" 2>/dev/null || true
  sleep 120
done
