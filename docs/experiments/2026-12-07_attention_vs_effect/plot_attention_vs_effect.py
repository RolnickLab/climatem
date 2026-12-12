"""Figure for az1 from attention_vs_effect_models.csv / _inputs.csv (written by attention_vs_effect.py).

Three rows, one column per trained model, CO2 in blue and CH4 in orange throughout:
- top: the gates of the CO2 and CH4 inputs (dot = mean, bar = lowest to highest input);
- middle: the attention weight on the CO2 inputs and on the CH4 inputs (sum over the inputs of the gas);
- bottom: what the rollout does - warming by the end of ssp370 that disappears when the gas's inputs are held at
  their 2015 values; dashed lines = the 3-layer ocean's answer to each gas.

Writes attention_vs_effect.png (1728 x 590 at 100 dpi equivalent, fits a slide).

Usage: python plot_attention_vs_effect.py <CO2 physics K> <CH4 physics K>
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

X = Path(__file__).parent
PHYS = {"CO2": float(sys.argv[1]), "CH4": float(sys.argv[2])}
COL = {"CO2": "#0072B2", "CH4": "#D55E00"}
INK = "#141414"
models = list(csv.DictReader(open(X / "attention_vs_effect_models.csv")))
inputs = list(csv.DictReader(open(X / "attention_vs_effect_inputs.csv")))
names = [m["model"] for m in models]
x = np.arange(len(names))
w = 0.36

fig, axes = plt.subplots(3, 1, figsize=(17.28, 5.9), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.35]})
top, mid, bot = axes
for k, gas in enumerate(("CO2", "CH4")):
    off = (k - 0.5) * w
    gates = [[float(r["gate"]) for r in inputs if r["model"] == n and r["input"].startswith(gas)] for n in names]
    top.vlines(x + off, [min(g) for g in gates], [max(g) for g in gates], color=COL[gas], lw=5, alpha=0.35)
    top.plot(x + off, [np.mean(g) for g in gates], "o", color=COL[gas], ms=7)
    mid.bar(x + off, [float(m[f"attention_{gas}"]) for m in models], w * 0.92, color=COL[gas])
    bot.bar(x + off, [float(m[f"rollout_{gas}_K"]) for m in models], w * 0.92, color=COL[gas])
    bot.axhline(PHYS[gas], color=COL[gas], lw=1.6, ls=(0, (5, 3)))
top.set_ylim(0, 1.08)
top.set_ylabel("gate of the inputs\n(1 = open)", fontsize=11)
mid.set_ylabel("attention weight\non the inputs", fontsize=11)
bot.set_ylabel("warming lost when the\ninputs stay at 2015 [K]", fontsize=11)
bot.axhline(0, color="#555555", lw=0.8)
bot.set_xticks(x)
ticks = [n.split("; ", 1)[1].replace(", ", ",\n").replace("; ", "\n").replace("CO2", "CO$_2$") for n in names]
bot.set_xticklabels(ticks, fontsize=10.5)
for ax in axes:
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=10.5)
    ax.set_xlim(-0.6, len(names) - 0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
split = next((i for i, n in enumerate(names) if n.startswith("no maps")), None)
if split:
    for ax in axes:
        ax.axvline(split - 0.5, color="#888888", lw=1.0)
    top.text((split - 1) / 2, 1.13, "trained with the aerosol maps", ha="center", fontsize=12, color=INK)
    top.text((split + len(names) - 1) / 2, 1.13, "trained without the aerosol maps", ha="center", fontsize=12, color=INK)
handles = [
    Patch(color=COL["CO2"], label="CO$_2$ inputs"),
    Patch(color=COL["CH4"], label="CH$_4$ inputs"),
    Line2D([], [], color="#555555", lw=1.6, ls=(0, (5, 3)), label="bottom row: the ocean equation's answer to that gas"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(X / "attention_vs_effect.png", facecolor="white")
print("wrote", X / "attention_vs_effect.png")
