"""Compute confidence intervals and paired tests from saved evaluation predictions.

Example:
    python scripts/analyze_predictions.py \
      --predictions R0=runs/seed0_r0/eval_predictions.jsonl \
                    R2=runs/seed0_r2/eval_predictions.jsonl \
      --split test --out results/paired_seed0.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit.statistics import (  # noqa: E402
    bootstrap_mean_ci,
    mcnemar_exact,
    paired_bootstrap_difference,
)


def read_predictions(path: Path, split: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") != split:
                continue
            pid = row["problem_id"]
            if pid in rows:
                raise ValueError(f"{path}: duplicate {split} prediction for {pid}")
            rows[pid] = row
    if not rows:
        raise ValueError(f"{path}: no predictions for split={split!r}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="+", required=True, help="name=JSONL pairs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--confidence", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    by_model = {}
    for spec in a.predictions:
        name, raw_path = spec.split("=", 1)
        if name in by_model:
            raise ValueError(f"duplicate model name {name!r}")
        by_model[name] = read_predictions(Path(raw_path), a.split)

    summary: dict = {"split": a.split, "models": {}, "comparisons": {}}
    for i, (name, rows) in enumerate(by_model.items()):
        values = [bool(row["answer_correct"]) for row in rows.values()]
        mean, lo, hi = bootstrap_mean_ci(
            values, a.confidence, a.resamples, a.seed + i,
        )
        summary["models"][name] = {
            "n": len(values),
            "accuracy": mean,
            "ci_low": lo,
            "ci_high": hi,
        }

    for pair_index, ((left_name, left), (right_name, right)) in enumerate(
        itertools.combinations(by_model.items(), 2)
    ):
        common = sorted(set(left) & set(right))
        if len(common) != len(left) or len(common) != len(right):
            raise ValueError(
                f"{left_name} and {right_name} do not contain identical problem IDs"
            )
        left_values = [bool(left[pid]["answer_correct"]) for pid in common]
        right_values = [bool(right[pid]["answer_correct"]) for pid in common]
        estimate, lo, hi = paired_bootstrap_difference(
            left_values,
            right_values,
            a.confidence,
            a.resamples,
            a.seed + 10_000 + pair_index,
        )
        summary["comparisons"][f"{left_name}_minus_{right_name}"] = {
            "n": len(common),
            "accuracy_difference": estimate,
            "ci_low": lo,
            "ci_high": hi,
            "mcnemar": mcnemar_exact(left_values, right_values),
        }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
