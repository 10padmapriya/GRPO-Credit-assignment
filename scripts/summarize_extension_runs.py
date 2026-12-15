"""Summarize the R1 prefix and R4 recovery extensions from saved artifacts."""
import argparse
import json
from pathlib import Path
import statistics


CONDITIONS = {"R1": "r1_seed{}", "R4": "r4_recovery_seed{}"}
METRICS = ("genuine_correction", "false_correction", "carried", "answer_correct")
POINTS = ("early", "middle", "late")


def read(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    recovery = {}
    for name in ("recovery_nikitha", "recovery_teammate", "recovery_extra"):
        recovery.update(read(a.repo / "results" / name / "summary.json"))
    root = a.repo / "runs/confirmatory"
    results = {}
    for condition, pattern in CONDITIONS.items():
        seeds = []
        for seed in range(3):
            run = root / pattern.format(seed)
            config = read(run / "config.json")
            assert config["seed"] == seed and config["reward"] == condition
            manifest = read(run / "split_manifest.json")
            baseline = read(root / f"r0_seed{seed}" / "split_manifest.json")
            for split in ("train", "dev", "test", "challenge"):
                assert manifest["splits"][split]["sha256"] == baseline["splits"][split]["sha256"]
            with (run / "log.jsonl").open() as f:
                final = {
                    r["split"]: {"accuracy": r["acc"], "finished": r["finished"]}
                    for r in map(json.loads, f)
                    if r.get("update") == config["updates"] and r.get("split") in ("test", "challenge")
                }
            assert set(final) == {"test", "challenge"}
            e4 = recovery[f"{condition}_seed{seed}"]
            assert all(e4[k]["n"] == 200 for k in POINTS)
            seeds.append({
                "seed": seed, "device": config["device"], "injection_fraction": config["injection_fraction"],
                "test": final["test"], "challenge": final["challenge"],
                "recovery": {k: {m: e4[k][m] for m in METRICS} for k in POINTS},
            })
        results[condition] = {
            "seeds": seeds,
            "test_mean": statistics.mean(r["test"]["accuracy"] for r in seeds),
            "challenge_mean": statistics.mean(r["challenge"]["accuracy"] for r in seeds),
            "recovery_means": {
                point: {m: statistics.mean(r["recovery"][point][m] for r in seeds) for m in METRICS}
                for point in POINTS
            },
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2) + "\n")
    for name, row in results.items():
        print(name, f"test {100*row['test_mean']:.2f}%, challenge {100*row['challenge_mean']:.2f}%,",
              f"early verified recovery {100*row['recovery_means']['early']['genuine_correction']:.2f}%")


if __name__ == "__main__":
    main()
