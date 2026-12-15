"""Rescore all saved GSM8K completions and write a consolidated analysis."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
import math
from pathlib import Path
import random
import statistics
import sys
from xml.sax.saxutils import escape

GROUP_NAMES = {
    "base": "Warm-up", "R0": "R0", "R1": "R1", "R2s": "R2-scalar",
    "R2l": "R2-local", "R3": "R3-local", "R4": "R4",
}
MAIN = ("R0", "R2s", "R2l", "R3")


@lru_cache(maxsize=2048)
def binomial_cdf(n, p):
    if p <= 0:
        return (1.0,)
    if p >= 1:
        return (0.0,) * n + (1.0,)
    first = math.lgamma(n + 1)
    logp, logq = math.log(p), math.log1p(-p)
    cdf, total = [], 0.0
    for k in range(n + 1):
        total += math.exp(first - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                          + k * logp + (n - k) * logq)
        cdf.append(total)
    return tuple(x / total for x in cdf)


def confidence_interval(values, seed, draws=10_000):
    """Percentile bootstrap for empirical paired outcomes in {-1, 0, 1}."""
    n = len(values)
    pos = values.count(1) / n
    neg = values.count(-1) / n
    conditional_neg = neg / (1 - pos) if pos < 1 else 0.0
    rng = random.Random(seed)
    cdf = binomial_cdf(n, pos)
    samples = []
    for _ in range(draws):
        a = bisect_left(cdf, rng.random())
        b = bisect_left(binomial_cdf(n - a, conditional_neg), rng.random()) if conditional_neg else 0
        samples.append((a - b) / n)
    samples.sort()
    def quantile(q):
        i = q * (draws - 1)
        lo = int(i)
        return samples[lo] + (i - lo) * (samples[lo + 1] - samples[lo])
    return [quantile(.025), quantile(.975)]


def holm(rows):
    maximum = 0
    ordered = sorted(rows, key=lambda x: x["mcnemar"]["p_value"])
    for i, row in enumerate(ordered):
        maximum = min(1, max(maximum, (len(ordered) - i) * row["mcnemar"]["p_value"]))
        row["holm_p"] = maximum


def figure(path, groups, models):
    def x(v):
        return 172 + (100 * v - 36) * 34
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="540" height="300" viewBox="0 0 540 300" role="img">',
            '<title>GSM8K exact match after boxed-answer re-scoring</title>',
            '<rect width="540" height="300" fill="white"/>',
            '<g font-family="Arial, sans-serif" fill="#192c3a">',
            '<text x="18" y="28" font-size="17" font-weight="bold">GSM8K exact match</text>']
    for tick in range(36, 47, 2):
        xp = x(tick / 100)
        body += [f'<path d="M{xp} 45V255" stroke="#dfe5ea"/>',
                 f'<text x="{xp}" y="275" font-size="10" text-anchor="middle">{tick}%</text>']
    bx = x(models["base"]["accuracy"])
    body += [f'<path d="M{bx:.2f} 45V255" stroke="#62758a" stroke-dasharray="4 4"/>']
    for i, (group, keys) in enumerate(groups.items()):
        y = 57 + i * 31
        label = GROUP_NAMES[group]
        if group in ("R1", "R4"):
            label += " (exploratory)"
        body += [f'<text x="18" y="{y+4}" font-size="12">{escape(label)}</text>']
        for j, key in enumerate(keys):
            body += [f'<circle cx="{x(models[key]["accuracy"]):.2f}" cy="{y+4*(j-(len(keys)-1)/2):.2f}" r="3.2" fill="#227c83"/>']
        mean = statistics.mean(models[k]["accuracy"] for k in keys)
        mx = x(mean)
        body += [f'<path d="M{mx:.2f} {y-8}v16" stroke="#192c3a" stroke-width="2"/>']
    body += ['<text x="18" y="290" font-size="10">Dots show checkpoints. Dark ticks show condition means. Dashed line marks warm-up.</text></g></svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--extra-results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parser-file", type=Path, help="Optional exact upstream parser for a pre-sync local audit.")
    args = ap.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    sys.path.insert(0, str(repo))
    from grpo_credit.statistics import mcnemar_exact
    if args.parser_file:
        spec = spec_from_file_location("upstream_benchmarks", args.parser_file)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        parse_answer = module.predicted_answer
    else:
        from grpo_credit.benchmarks import predicted_answer
        parse_answer = predicted_answer
    assert parse_answer(r"Thus \boxed{18 \text{ dollars}}") == "18", "Use the boxed-answer parser from team main"
    root = args.extra_results or repo / "results/gsm8k_extra"
    sources = [repo / f"results/gsm8k_{who}/predictions.jsonl" for who in ("nikitha", "teammate")]
    sources.append(root / "predictions.jsonl")
    by_model, questions = defaultdict(dict), {}
    extra_rows = {}
    for source in sources:
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                key, i = row["model"], row["dataset_index"]
                assert questions.setdefault(i, (row["question"], row["gold"])) == (row["question"], row["gold"])
                assert i not in by_model[key]
                value = parse_answer(row["completion"])
                scored = {"prediction": value, "correct": value == row["gold"]}
                by_model[key][i] = scored
                if source == sources[-1]:
                    extra_rows[key, i] = {"model": key, "dataset_index": i, "gold": row["gold"], **scored}
    ids = sorted(questions)
    assert ids == list(range(1319)) and len(by_model) == 19
    assert all(set(rows) == set(ids) for rows in by_model.values())
    assert len(extra_rows) == 6595
    groups = {"base": ["base"]}
    groups.update({k: [f"{k}_seed{s}" for s in range(3)] for k in GROUP_NAMES if k != "base"})
    models = {}
    correctness = {}
    for seed, (key, rows) in enumerate(sorted(by_model.items())):
        values = [int(rows[i]["correct"]) for i in ids]
        correctness[key] = values
        models[key] = {"n": len(ids), "correct": sum(values),
                       "accuracy": statistics.mean(values),
                       "parsed": sum(rows[i]["prediction"] is not None for i in ids),
                       "parse_rate": statistics.mean(rows[i]["prediction"] is not None for i in ids),
                       "ci95": confidence_interval(values, seed)}
    def compare(left, right, seed):
        a, b = correctness[left], correctness[right]
        diff = [x-y for x,y in zip(a,b)]
        return {"left": left, "right": right, "difference": statistics.mean(diff),
                "ci95": confidence_interval(diff, seed), "mcnemar": mcnemar_exact(a,b)}
    families = {"main_vs_warmup": [compare(k, "base", 100+i)
                                  for i,k in enumerate(m for g in MAIN for m in groups[g])],
                "exploratory_vs_warmup": [compare(k, "base", 150+i)
                                         for i,k in enumerate(groups["R1"]+groups["R4"])]}
    for s in range(3):
        families[f"main_seed{s}"] = [compare(l,r,200+s*10+j) for j,(l,r) in enumerate(
            combinations([f"{g}_seed{s}" for g in MAIN],2))]
    for rows in families.values():
        holm(rows)
    result = {"parser": "Team boxed-answer parser at a29f0c0",
              "inputs": [str(p.relative_to(repo)) if repo in p.parents else "external gsm8k_extra/predictions.jsonl" for p in sources],
              "n_completions": len(by_model)*len(ids), "models":models,
              "means": {GROUP_NAMES[g]: statistics.mean(models[k]["accuracy"] for k in keys)
                        for g, keys in groups.items()}, "paired":families}
    merged = out / "results/merged"
    merged.mkdir(parents=True, exist_ok=True)
    (merged/"gsm8k_all_runs_corrected.json").write_text(json.dumps(result,indent=2)+"\n")
    extra_file = out / "results/gsm8k_extra/predictions_corrected.jsonl"
    extra_file.parent.mkdir(parents=True,exist_ok=True)
    with extra_file.open("w") as f:
        for key in sorted(extra_rows):
            f.write(json.dumps(extra_rows[key])+"\n")
    figure(out/"figures/gsm8k_all_runs_corrected.svg", groups, models)
    print(json.dumps(result["means"], indent=2))
    print("Holm p < .05:", {k:sum(r["holm_p"]<.05 for r in v) for k,v in families.items()})


if __name__ == "__main__":
    main()
