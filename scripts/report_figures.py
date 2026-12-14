"""Report figures from results/report/report_tables.json (run scripts/report_tables.py first).

    python scripts/report_figures.py        # needs matplotlib
Writes results/report/fig_*.png and .pdf.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "report"
T = json.loads((OUT / "report_tables.json").read_text())

STYLE = {  # colour, marker, filled
    "R0": ("#257de0", "o", True),
    "R2-scalar": ("#f47230", "s", False),
    "R2-local": ("#f47230", "s", True),
    "R3-local": ("#00b894", "D", True),
    "R4 (recovery)": ("#8a5cc2", "^", True),
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def dots(ax, metric, title, conds, warm=None):
    for i, c in enumerate(conds):
        col, mk, filled = STYLE[c]
        vals = [100 * v for v in T["summary"][c][metric]["values"]]
        xs = [i + (j - (len(vals) - 1) / 2) * 0.13 for j in range(len(vals))]
        ax.scatter(xs, vals, marker=mk, s=34, zorder=3, color=col if filled else "white",
                   edgecolor=col, linewidth=1.3)
        ax.hlines(sum(vals) / len(vals), i - 0.3, i + 0.3, color=col, linewidth=2, zorder=2)
    if warm is not None:
        ax.axhline(100 * warm, color="#9c9c9c", linestyle="--", linewidth=1)
        ax.text(len(conds) - 0.45, 100 * warm, "warm-up", color="#6b6b6b", fontsize=8, va="bottom", ha="right")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace(" (recovery)", "") for c in conds])
    ax.set_title(title, fontsize=9)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.7)
    ax.set_axisbelow(True)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(MultipleLocator(10 if hi - lo > 25 else 5))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


conds = [c for c in STYLE if c in T["summary"]]
main = [c for c in conds if c != "R4 (recovery)"]
warm = T.get("warmup") or {}

# Figure A: test and challenge accuracy per seed.
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
dots(axes[0], "test", "Test accuracy (8 steps, n = 500)", conds, warm.get("test"))
dots(axes[1], "challenge", "Challenge accuracy (12 steps, n = 200)", conds, warm.get("challenge"))
fig.text(0.5, -0.03, "Markers = seeds; bar = mean. Hollow squares = R2-scalar, filled = R2-local.",
         ha="center", fontsize=8, color="#555555")
fig.tight_layout()
save(fig, "fig_accuracy_by_condition")

# Figure B: the challenge gain is a finishing effect.
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
dots(axes[0], "challenge_finished", "Challenge answers finished within 320 tokens", conds)
dots(axes[1], "challenge_acc_if_finished", "Challenge accuracy among finished answers", conds)
fig.tight_layout()
save(fig, "fig_challenge_finishing")

# Figure C: planted-error outcomes for models with recovery results.
rec = T["recovery"]
names = [n for n in rec]
if names:
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.1), sharey=True)
    for ax, point in zip(axes, ("early", "middle", "late")):
        carried = [100 * rec[n][point]["carried"] for n in names]
        genuine = [100 * rec[n][point].get("genuine_correction", 0) for n in names]
        false = [100 * rec[n][point].get("false_correction", 0) for n in names]
        xs = range(len(names))
        ax.bar(xs, carried, color="#9c9c9c", label="carried to the end")
        ax.bar(xs, false, bottom=carried, color="#f47230", label="false correction")
        ax.bar(xs, genuine, bottom=[a + b for a, b in zip(carried, false)], color="#00b894",
               label="genuine correction")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([n.replace("_seed", " s").replace("base", "warm-up") for n in names],
                           rotation=60, ha="right", fontsize=7.5)
        ax.set_title(f"Planted {point}", fontsize=9)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig_planted_errors")
print("figures written to", OUT)
