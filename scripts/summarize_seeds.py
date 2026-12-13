"""Aggregate final-test metrics across independently trained seeds.

Example:
    python scripts/summarize_seeds.py --groups \
      R0=runs/r0_seed0,runs/r0_seed1,runs/r0_seed2 \
      R2_local=runs/r2_local_seed0,runs/r2_local_seed1,runs/r2_local_seed2 \
      --out results/across_seeds.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit.statistics import bootstrap_mean_ci  # noqa: E402


def final_test_record(run: Path) -> dict:
    matches = []
    with (run / "log.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("type") == "eval" and row.get("split") == "test":
                matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"{run}: expected exactly one final-test record, found {len(matches)}")
    return matches[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", required=True, help="condition=run1,run2,...")
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    output = {"metric": a.metric, "conditions": {}}
    for index, spec in enumerate(a.groups):
        name, raw_runs = spec.split("=", 1)
        runs = [Path(path) for path in raw_runs.split(",")]
        records = [final_test_record(run) for run in runs]
        values = [float(record[a.metric]) for record in records]
        mean, lo, hi = bootstrap_mean_ci(values, n_resamples=a.resamples, seed=a.seed + index)
        output["conditions"][name] = {
            "n_seeds": len(values),
            "values": values,
            "mean": mean,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "seed_bootstrap_ci_low": lo,
            "seed_bootstrap_ci_high": hi,
            "runs": [str(run) for run in runs],
        }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
