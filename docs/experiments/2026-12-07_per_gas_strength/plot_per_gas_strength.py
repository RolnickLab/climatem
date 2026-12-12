"""Figure for the per-gas test, from per_gas_strength.csv and eval_abrupt-4xCO2/summary.csv.

Three panels, one group of bars per trained model (three seeds with one strength shared by the two gases, three
seeds with one strength per gas), CO2 in blue and CH4 in orange:
- left: the learned strength with which the next z2 follows the ocean's answer to each gas;
- middle: warming by the end of ssp370 that disappears when the gas is held at its 2015 value; dashed lines = the
  3-layer ocean's own answer to each gas;
- right: warming in years 41 to 50 of abrupt-4xCO2 (never trained on); dashed line = NorESM2-LM.

Writes per_gas_strength.png (1728 x 590 at 100 dpi equivalent, fits a slide).

Usage: python plot_per_gas_strength.py <CO2 physics K> <CH4 physics K>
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
PHYS = {"co2": float(sys.argv[1]), "ch4": float(sys.argv[2])}
COL = {"co2": "#0072B2", "ch4": "#D55E00"}
GREY = "#555555"
models = list(csv.DictReader(open(X / "per_gas_strength.csv")))
x4 = list(csv.DictReader(open(X / "eval_abrupt-4xCO2" / "summary.csv")))
names = [m["model"] for m in models]
x = np.arange(len(names))
w = 0.36

fig, (left, mid, right) = plt.subplots(1, 3, figsize=(17.28, 5.9), dpi=200, gridspec_kw={"width_ratios": [1, 1, 0.8]})
for k, gas in enumerate(("co2", "ch4")):
    off = (k - 0.5) * w
    left.bar(x + off, [float(m[f"strength_{gas}"]) for m in models], w * 0.92, color=COL[gas])
    mid.bar(x + off, [float(m[f"effect_{gas}_K"]) for m in models], w * 0.92, color=COL[gas])
    mid.axhline(PHYS[gas], color=COL[gas], lw=1.6, ls=(0, (5, 3)))
right.bar(x, [float(r["pred_K_y41-50"]) for r in x4], 0.6, color=GREY)
right.axhline(float(x4[0]["true_K_y41-50"]), color="#141414", lw=1.6, ls=(0, (5, 3)))
left.set_ylabel("learned strength of the gas", fontsize=12)
mid.set_ylabel("warming lost when the gas\nstays at 2015 [K], ssp370", fontsize=12)
right.set_ylabel("warming in years 41 to 50\nof abrupt-4xCO$_2$ [K]", fontsize=12)
split = next(i for i, n in enumerate(names) if n.startswith("per gas"))
for ax in (left, mid, right):
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n.split(", ")[1] for n in names], fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=11)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.axvline(split - 0.5, color="#888888", lw=1.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    top = ax.get_ylim()[1]
    ax.set_ylim(ax.get_ylim()[0], top * 1.12)
    ax.text((split - 1) / 2, top * 1.06, "one strength\nfor both gases", ha="center", va="center", fontsize=11)
    ax.text((split + len(names) - 1) / 2, top * 1.06, "one strength\nper gas", ha="center", va="center", fontsize=11)
handles = [
    Patch(color=COL["co2"], label="CO$_2$"),
    Patch(color=COL["ch4"], label="CH$_4$"),
    Line2D([], [], color=GREY, lw=1.6, ls=(0, (5, 3)), label="middle: the 3-layer ocean's answer to that gas; right: NorESM2-LM"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(X / "per_gas_strength.png", facecolor="white")
print("wrote", X / "per_gas_strength.png")
