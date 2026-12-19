"""Render the 1280x860 dark demo card for Day 24 from results.json."""
import json
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})


def f1(x):
    return str(Decimal(repr(round(x * 100, 4))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 24  |  90.7% ACROSS 101 OBJECT CATEGORIES", fontsize=25,
         weight="bold", color="#ffffff")
fig.text(0.045, 0.893, "Caltech-101 - 6,071 training photos, configuration chosen on validation, test scored once",
         fontsize=12.5, color=DIM)

# left: accuracy bars
rows = [
    ("majority class", R["majority"]["test"], "#484f58"),
    ("colour hist + logreg", R["colour_hist_logreg"]["test"], "#484f58"),
    ("32x32 pixels + logreg", R["pixels32_logreg"]["test"], "#484f58"),
    ("nearest centroid, no training", R["nearest_centroid"]["test"], "#58a6ff"),
    ("linear head on ImageNet feats", R["head_test_once"]["test"], "#3fb950"),
]
ax = fig.add_axes([0.30, 0.40, 0.34, 0.42])
ax.set_facecolor("#11161d")
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] * 100 for r in rows], 0.6, color=[r[2] for r in rows])
for yy, (name, v, _) in zip(y, rows):
    ax.text(v * 100 + 1.5, yy, f1(v) + "%", va="center", fontsize=11, color="#ffffff")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
ax.set_xlim(0, 108)
ax.set_xlabel("top-1 on the 1,303 test photos (%)", fontsize=10.5, labelpad=4)
ax.grid(axis="x", color="#21262d", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="x", labelsize=9.5)

# right: reliability diagram, before and after temperature scaling
ax2 = fig.add_axes([0.72, 0.40, 0.24, 0.42])
ax2.set_facecolor("#11161d")
ax2.plot([0, 1], [0, 1], "--", color="#484f58", lw=1.4, label="perfect calibration")
for key, colour, label in (("before", "#f85149", "before: ECE 0.1785"),
                           ("after", "#3fb950", "after: ECE 0.0124")):
    pts = R["reliability"][key]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax2.plot(xs, ys, "o-", color=colour, lw=2.0, ms=4, label=label)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1.02)
ax2.set_xlabel("predicted confidence", fontsize=10.5, labelpad=3)
ax2.set_ylabel("observed accuracy", fontsize=10.5, labelpad=3)
ax2.grid(color="#21262d", lw=0.7)
ax2.set_axisbelow(True)
ax2.tick_params(labelsize=9)
ax2.legend(loc="upper left", frameon=True, facecolor="#11161d", edgecolor="#30363d",
           fontsize=8.5, labelcolor=FG)

T = R["reliability"]["temperature"]
fig.text(0.045, 0.275, f"Confidence was broken: ECE {R['reliability']['ece_before']:.4f} -> "
         f"{R['reliability']['ece_after']:.4f} with one temperature (T = {T}), accuracy unchanged at "
         f"{f1(R['head_test_once']['test'])}%.", fontsize=12.5, color="#3fb950", weight="bold")
fig.text(0.045, 0.215, f"Frozen ImageNet features + a linear head: validation {f1(R['head_test_once']['val'])}%, "
         f"test {f1(R['head_test_once']['test'])}% (1,303 photos each).", fontsize=12.5,
         color="#d29922", weight="bold")
fig.text(0.045, 0.155, "60 photos per category. ResNet-18 features at 160px, one CPU core, seed 0.",
         fontsize=12.5, color="#58a6ff", weight="bold")
fig.text(0.045, 0.085, "github.com/youssefdahroug/ai-caltech   101 classes, 1,303 test photos, seed 0",
         fontsize=11, color=DIM)
fig.text(0.045, 0.035, "Head epochs and weight decay chosen on the validation split; test scored once, after locking.",
         fontsize=10, color="#8b949e")

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
