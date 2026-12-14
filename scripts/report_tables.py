"""Build every confirmatory number used in REPORT_DRAFT.md from saved run artifacts.

Reads runs/confirmatory/*/eval_predictions.jsonl (final update only), the recovery
and GSM8K result folders, and writes results/report/report_tables.{json,md}.
No model or GPU is needed.

    python scripts/report_tables.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grpo_credit.statistics import mcnemar_exact, paired_bootstrap_difference  # noqa: E402

RUNS = ROOT / "runs" / "confirmatory"
OUT = ROOT / "results" / "report"
CONDITIONS = {
    "R0": "r0_seed{}",
    "R2-scalar": "r2_scalar_seed{}",
    "R2-local": "r2_local_seed{}",
    "R3-local": "r3_local_seed{}",
}
EXTRA = {"R4 (recovery)": ["r4_recovery_seed0"]}
SEEDS = (0, 1, 2)
HARD_STEP = 1  # zero-based index of the modulo step (step 2)


def load(run: str) -> dict[str, dict[str, dict]]:
    """Return {split: {problem_id: row}} for the last update of each split."""
    rows: dict[str, list[dict]] = {}
    for line in open(RUNS / run / "eval_predictions.jsonl"):
        r = json.loads(line)
        rows.setdefault(r["split"], []).append(r)
    out = {}
    for split, rs in rows.items():
        last = max(r["update"] for r in rs)
        out[split] = {r["problem_id"]: r for r in rs if r["update"] == last}
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def run_metrics(run: str) -> dict:
    d = load(run)
    te, ch = list(d["test"].values()), list(d["challenge"].values())
    fin = [r for r in ch if r["finished"]]
    labels = [lab for r in te for lab in (r["labels"] or [])]
    first = [r["first_error"] for r in te]
    cfg = json.load(open(RUNS / run / "config.json"))
    dev_last = d["dev"]
    return {
        "run": run,
        "device": cfg.get("device"),
        "dev": mean(r["answer_correct"] for r in dev_last.values()),
        "test": mean(r["answer_correct"] for r in te),
        "test_all_equations": mean(all(r["equation_correct"] or [False]) and r["finished"] for r in te),
        "hard_step": mean(r["absolute"][HARD_STEP] for r in te if len(r["absolute"] or []) > HARD_STEP),
        "easy_steps": mean(a for r in te for i, a in enumerate(r["absolute"] or []) if i != HARD_STEP),
        "new_error_share": mean(lab == "new_error" for lab in labels),
        "propagated_share": mean(lab == "propagated" for lab in labels),
        "first_error_at_mod": mean(f == HARD_STEP + 1 for f in first),  # first_error is 1-based
        "first_error_after_mod": mean(f is not None and f > HARD_STEP + 1 for f in first),
        "challenge": mean(r["answer_correct"] for r in ch),
        "challenge_finished": len(fin) / len(ch),
        "challenge_acc_if_finished": mean(r["answer_correct"] for r in fin),
    }


def paired(left_run: str, right_run: str, split: str) -> dict:
    a, b = load(left_run)[split], load(right_run)[split]
    ids = sorted(set(a) & set(b))
    if len(ids) != len(a) or len(ids) != len(b):
        raise ValueError(f"{left_run} vs {right_run}: problem IDs differ on {split}")
    lv = [bool(b[i]["answer_correct"]) for i in ids]  # condition
    rv = [bool(a[i]["answer_correct"]) for i in ids]  # R0
    diff, lo, hi = paired_bootstrap_difference(lv, rv)
    m = mcnemar_exact(lv, rv)
    return {"n": len(ids), "diff": diff, "ci_low": lo, "ci_high": hi,
            "only_condition": m["left_only_correct"], "only_R0": m["right_only_correct"],
            "p": m["p_value"]}


def recovery_table() -> dict:
    out = {}
    for folder in ("recovery_teammate", "recovery_nikitha"):
        p = ROOT / "results" / folder / "summary.json"
        if p.exists():
            for model, v in json.load(open(p)).items():
                out.setdefault(model, {p_: v[p_] for p_ in ("early", "middle", "late") if p_ in v})
    return out


def gsm8k_table() -> dict:
    out = {}
    for folder in ("gsm8k_teammate", "gsm8k_nikitha"):
        p = ROOT / "results" / folder / "summary.json"
        if p.exists():
            for model, v in json.load(open(p))["models"].items():
                out.setdefault(model, v)
    return out


def pct(x):
    return f"{100 * x:.1f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {c: [pat.format(s) for s in SEEDS] for c, pat in CONDITIONS.items()} | EXTRA
    per_run = {c: [run_metrics(r) for r in rs if (RUNS / r).exists()] for c, rs in runs.items()}
    metrics = ["test", "challenge", "challenge_finished", "challenge_acc_if_finished", "hard_step",
               "easy_steps", "new_error_share", "propagated_share", "first_error_at_mod",
               "first_error_after_mod", "test_all_equations", "dev"]
    summary = {}
    for c, ms in per_run.items():
        summary[c] = {}
        for k in metrics:
            vals = [m[k] for m in ms]
            summary[c][k] = {"values": vals, "mean": mean(vals),
                             "sd": statistics.stdev(vals) if len(vals) > 1 else None}
    pairs = {}
    for c, pat in CONDITIONS.items():
        if c == "R0":
            continue
        for split in ("test", "challenge"):
            for s in SEEDS:
                pairs[f"{c}|{split}|{s}"] = paired(f"r0_seed{s}", pat.format(s), split)
    for split in ("test", "challenge"):
        pairs[f"R3-local_vs_R2-local|{split}"] = [paired(f"r2_local_seed{s}", f"r3_local_seed{s}", split) for s in SEEDS]
        pairs[f"R2-local_vs_R2-scalar|{split}"] = [paired(f"r2_scalar_seed{s}", f"r2_local_seed{s}", split) for s in SEEDS]
    base = load("warmup_baseline") if (RUNS / "warmup_baseline" / "eval_predictions.jsonl").exists() else None
    result = {"per_run": per_run, "summary": summary, "paired": pairs,
              "recovery": recovery_table(), "gsm8k": gsm8k_table(),
              "warmup": {k: mean(r["answer_correct"] for r in v.values()) for k, v in base.items()} if base else None}
    (OUT / "report_tables.json").write_text(json.dumps(result, indent=2) + "\n")

    md = ["# Confirmatory report tables", "", "Generated by `scripts/report_tables.py`.", ""]
    md += ["## Final metrics by condition (mean ± SD over seeds; individual seeds in brackets)", "",
           "| Condition | Test | 12-step challenge | Challenge finished | Challenge acc. if finished |",
           "|---|---:|---:|---:|---:|"]
    for c, s in summary.items():
        cells = []
        for k in ("test", "challenge", "challenge_finished", "challenge_acc_if_finished"):
            v = s[k]
            sd = f" ± {100 * v['sd']:.1f}" if v["sd"] is not None else ""
            cells.append(f"{pct(v['mean'])}{sd} [{', '.join(pct(x) for x in v['values'])}]")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += ["", "## Step-level diagnostics on the test set (means over seeds)", "",
           "| Condition | Hard step | Easy steps | New-error steps | Propagated steps | First error at mod | First error after mod |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for c, s in summary.items():
        md.append(f"| {c} | " + " | ".join(pct(s[k]["mean"]) for k in (
            "hard_step", "easy_steps", "new_error_share", "propagated_share",
            "first_error_at_mod", "first_error_after_mod")) + " |")
    md += ["", "## Paired comparisons with R0 (same seed, same problems)", "",
           "| Condition | Split | Seed | Diff. vs R0 (95% CI) | Only cond. / only R0 correct | McNemar p |",
           "|---|---|---:|---:|---:|---:|"]
    for key, v in pairs.items():
        if isinstance(v, list):
            continue
        c, split, s = key.split("|")
        md.append(f"| {c} | {split} | {s} | {100 * v['diff']:+.1f} ({100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}) "
                  f"| {v['only_condition']} / {v['only_R0']} | {v['p']:.3g} |")
    for key in ("R2-local_vs_R2-scalar|test", "R2-local_vs_R2-scalar|challenge",
                "R3-local_vs_R2-local|test", "R3-local_vs_R2-local|challenge"):
        name, split = key.split("|")
        md += ["", f"### {name.replace('_vs_', ' vs ')} ({split})", "",
               "| Seed | Diff. (95% CI) | McNemar p |", "|---:|---:|---:|"]
        for s, v in zip(SEEDS, pairs[key]):
            md.append(f"| {s} | {100 * v['diff']:+.1f} ({100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}) | {v['p']:.3g} |")
    (OUT / "report_tables.md").write_text("\n".join(md) + "\n")
    print((OUT / "report_tables.md").read_text())


if __name__ == "__main__":
    main()
