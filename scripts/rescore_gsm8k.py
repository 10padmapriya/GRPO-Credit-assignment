"""Re-score saved GSM8K predictions with the current answer parser (no model needed).

The first GSM8K runs only read "Answer:" lines, but Qwen2.5-Instruct usually ends with
\\boxed{n}, so most correct answers were scored as unparsed. This script re-parses the
saved completions, keeps the originals as *_answer_line_only.*, and rewrites
predictions.jsonl and summary.json in the same format as evaluate_gsm8k.py.

    python scripts/rescore_gsm8k.py results/gsm8k_teammate
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo_credit.benchmarks import predicted_answer  # noqa: E402
from grpo_credit.statistics import bootstrap_mean_ci, mcnemar_exact, paired_bootstrap_difference  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args(argv)
    for folder in a.folders:
        seed = json.loads((folder / "config.json").read_text()).get("seed", 2026)
        for name in ("predictions.jsonl", "summary.json"):
            backup = folder / name.replace(".", "_answer_line_only.", 1)
            if not backup.exists():
                shutil.copy2(folder / name, backup)
        old = json.loads((folder / "summary_answer_line_only.json").read_text())
        rows_by_model: dict[str, list[dict]] = {}
        for line in (folder / "predictions_answer_line_only.jsonl").open():
            row = json.loads(line)
            row["prediction"] = predicted_answer(row["completion"])
            row["answer_correct"] = row["prediction"] == row["gold"]
            rows_by_model.setdefault(row["model"], []).append(row)
        with (folder / "predictions.jsonl").open("w") as f:
            for rows in rows_by_model.values():
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        summary = {"models": {}, "comparisons": {},
                   "note": "re-scored by scripts/rescore_gsm8k.py: Answer line, else last \\boxed{number}"}
        for i, (name, rows) in enumerate(rows_by_model.items()):
            acc, lo, hi = bootstrap_mean_ci([r["answer_correct"] for r in rows], seed=seed + i)
            summary["models"][name] = {
                "n": len(rows), "accuracy": acc, "ci_low": lo, "ci_high": hi,
                "parse_rate": sum(r["prediction"] is not None for r in rows) / len(rows),
                "seconds": old["models"].get(name, {}).get("seconds"),
            }
            print(f"{folder.name} {name}: {old['models'][name]['accuracy']:.3f} -> {acc:.3f} "
                  f"[{lo:.3f}, {hi:.3f}] parse {summary['models'][name]['parse_rate']:.3f}")
        for j, (left, right) in enumerate(itertools.combinations(rows_by_model, 2)):
            lv = [r["answer_correct"] for r in rows_by_model[left]]
            rv = [r["answer_correct"] for r in rows_by_model[right]]
            est, lo, hi = paired_bootstrap_difference(lv, rv, seed=seed + 10_000 + j)
            summary["comparisons"][f"{left}_minus_{right}"] = {
                "accuracy_difference": est, "ci_low": lo, "ci_high": hi, "mcnemar": mcnemar_exact(lv, rv)}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
