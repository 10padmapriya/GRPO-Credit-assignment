"""Report figures for H1-H3 from runs/main_*/log.jsonl and results/recovery/summary.json.

Only needs matplotlib (no torch):  python scripts/make_figures.py --out figures
Writes fig1_accuracy, fig2_hard_vs_easy, fig3_recovery as .png and .pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# fixed categorical order (validated: CVD dE >= 12.6). Orange/aqua are under 3:1 on white,
# so every series also gets a marker shape and a direct label.
STYLE = {
    "R0": dict(color="#257de0", marker="o", label="R0  final answer only"),
    "R2": dict(color="#f47230", marker="s", label="R2  step vs true value"),
    "R3": dict(color="#00b894", marker="D", label="R3  step vs own value"),
    "base": dict(color="#9c9c9c", marker="", label="before GRPO"),
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def setup():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def load_evals(name: str) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / f"runs/main_{name.lower()}/log.jsonl").open()]
    return [r for r in rows if r["type"] == "eval"]


def end_labels(ax, ends: dict[str, float], fmt="{:.0%}", min_gap=0.012):
    """Direct labels at the right end, nudged apart so they never collide."""
    items = sorted(ends.items(), key=lambda kv: kv[1])
    ys = []
    for _, y in items:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    x = ax.get_xlim()[1]
    for (name, y), yl in zip(items, ys):
        ax.annotate(f"{name} {fmt.format(y)}", (x, yl), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK, annotation_clip=False)


def save(fig, out: Path, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}")
    plt.close(fig)


def fig_accuracy(runs, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ends = {}
    for name, ev in runs.items():
        s = STYLE[name]
        x = [r["update"] for r in ev]
        y = [r["acc"] for r in ev]
        ax.plot(x, y, color=s["color"], marker=s["marker"], markersize=4.5, linewidth=2,
                label=s["label"], markeredgecolor="white", markeredgewidth=0.8)
        ends[name] = y[-1]
    se = (0.65 * 0.35 / 200) ** 0.5
    ax.errorbar([103], [0.65], yerr=[se], color=INK2, capsize=3, linewidth=1)
    ax.annotate("±1 SE", (103, 0.65 - se), xytext=(0, -9), textcoords="offset points",
                ha="center", fontsize=7, color=INK2)
    ax.set_xlim(-3, 106)
    ax.set_ylim(0.45, 0.72)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("GRPO update")
    ax.set_ylabel("test accuracy (final answer)")
    ax.set_title("Accuracy over training, 200 held-out 8-step problems", loc="left", fontsize=10, color=INK)
    end_labels(ax, ends)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out, "fig1_accuracy")


def fig_hard_easy(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, key, title in zip(axes, ("hard_step_acc", "easy_step_acc"),
                              ("Hard step (mod, step 2)", "Easy steps (+, −, ×)")):
        ends = {}
        for name, ev in runs.items():
            s = STYLE[name]
            x = [r["update"] for r in ev]
            y = [r[key] for r in ev]
            ax.plot(x, y, color=s["color"], marker=s["marker"], markersize=4.5, linewidth=2,
                    label=s["label"], markeredgecolor="white", markeredgewidth=0.8)
            ends[name] = y[-1]
        ax.set_xlim(-3, 103)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("GRPO update")
        end_labels(ax, ends)
    axes[0].set_ylim(0.6, 0.8)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("steps with the true value")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.subplots_adjust(wspace=0.28)
    save(fig, out, "fig2_hard_vs_easy")


def fig_recovery(summary, out):
    models = [m for m in ("base", "R0", "R2", "R3") if m in summary]
    points = ["early", "middle", "late"]
    ks = {"early": "step 1", "middle": "step 4", "late": "step 7"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    width = 0.2
    for ax, key, title, ylim in (
        (axes[0], "carried", "Carried the planted mistake to the end", (0, 1.05)),
        (axes[1], "fixed", "Corrected it (back to the true value)", (0, 0.12)),
    ):
        for j, m in enumerate(models):
            s = STYLE[m]
            xs = [i + (j - (len(models) - 1) / 2) * (width + 0.02) for i in range(len(points))]
            ys = [summary[m][p][key] for p in points]
            ax.bar(xs, ys, width=width, color=s["color"], label=s["label"], edgecolor="white", linewidth=1)
            if key == "carried":
                for x, y in zip(xs, ys):
                    if m in ("base", "R3"):
                        ax.annotate(f"{y:.0%}", (x, y), xytext=(0, 2), textcoords="offset points",
                                    ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(points)), [f"{p}\n({ks[p]})" for p in points])
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2 if key == "carried" else 0.02))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("where the wrong step was planted")
    axes[0].set_ylabel("share of 200 problems")
    axes[1].legend(loc="upper right", fontsize=7.5)
    fig.subplots_adjust(wspace=0.25)
    save(fig, out, "fig3_recovery")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    setup()
    runs = {n: load_evals(n) for n in ("R0", "R2", "R3")}
    fig_accuracy(runs, a.out)
    fig_hard_easy(runs, a.out)
    fig_recovery(json.loads((ROOT / "results/recovery/summary.json").read_text()), a.out)
    print(f"wrote 3 figures to {a.out}")


if __name__ == "__main__":
    main()
