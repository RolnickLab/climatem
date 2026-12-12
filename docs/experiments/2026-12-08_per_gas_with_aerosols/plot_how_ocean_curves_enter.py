"""Picture: how CO2 and CH4 enter the model when the ocean timing comes from FaIR (historical + ssp245 as the example).

Left: the amount of each gas (what Shan's original model is given). Middle: the same information after the ocean
equation, "warming the ocean surface would have by now from this gas alone" (what our variant is given instead).
Right: how the next z2 is made from it.

Usage: python plot_how_ocean_curves_enter.py <cache folder> [shared]
"shared" draws the variant with ONE learned strength for the sum of the two curves (file ..._shared.png).
"""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

D, X = sys.argv[1], Path(__file__).parent
SHARED = len(sys.argv) > 2 and sys.argv[2] == "shared"
BLUE, ORANGE = "#0072B2", "#D55E00"
load = lambda p: np.load(sorted(glob.glob(f"{D}/{p}"))[0])["data"].astype(np.float64)
hist = load("*scenarios_historical_channels_last*train+val_global.npz")[0, :, :, 0, 0]
ssp = load("*scenarios_ssp126_ssp245_channels_last*train+val_global.npz")[1, :, :, 0, 0]
gas = np.concatenate([hist, ssp]).reshape(-1, 12, 2).mean(1)  # annual: co2 kg, ch4 ppb
c = np.genfromtxt(X.parent / "2026-12-07_per_gas_strength" / "simple_fit_training_data_curves.csv", delimiter=",", names=True)
c = c[c["ssp"] == 245]
yr = c["year"]

fig = plt.figure(figsize=(15, 6.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], left=0.06, right=0.985, top=0.86, bottom=0.09, wspace=0.42, hspace=0.45)
rows = [
    ("CO$_2$", BLUE, gas[:, 0] / gas[:30, 0].mean(), "amount in the air [x the 1850 level]", c["ocean_co2_K"]),
    ("CH$_4$", ORANGE, gas[:, 1], "amount in the air [ppb]", c["ocean_ch4_K"]),
]
axes = []
for r, (name, colour, amount, unit, curve) in enumerate(rows):
    a, b = fig.add_subplot(gs[r, 0]), fig.add_subplot(gs[r, 1])
    a.plot(yr, amount, color=colour, lw=2.2)
    a.set_ylabel(unit, fontsize=9)
    b.plot(yr, curve, color=colour, lw=2.2)
    b.set_ylabel("warming so far from this gas alone [K]", fontsize=9)
    b.set_ylim(0, 1.8)
    for ax in (a, b):
        ax.set_xlim(1850, 2100)
        ax.set_xticks([1850, 1950, 2015, 2100])
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for y in (2014, 2100):
        i = int(y - 1850)
        b.plot([y], [curve[i]], "o", color=colour, ms=5)
        b.annotate(f"{curve[i]:.2f} K", (y, curve[i]), textcoords="offset points", xytext=(-6, 7), ha="right", fontsize=9, color=colour)
    axes.append((a, b))
    pa, pb = a.get_position(), b.get_position()
    fig.add_artist(FancyArrowPatch((pa.x1 + 0.008, pa.y0 + pa.height / 2), (pb.x0 - 0.045, pb.y0 + pb.height / 2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, color="0.3", lw=1.5))
    fig.text((pa.x1 + pb.x0 - 0.037) / 2, pa.y0 + pa.height / 2 + 0.035, "ocean\nequation", ha="center", fontsize=8.5, color="0.3")
axes[0][0].set_title("1. The gas itself\n(what Shan's original model is given)", fontsize=11)
axes[0][1].set_title("2. The warming curve of that gas\n(what the changed model is given instead)", fontsize=11)

ax = fig.add_subplot(gs[:, 2])
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(-0.16, 1)
ax.set_title("3. How next month's z2 is made", fontsize=11)


def box(y, text, colour, h=0.15, face="white"):
    ax.add_patch(FancyBboxPatch((0.04, y), 0.92, h, boxstyle="round,pad=0.012", fc=face, ec=colour, lw=1.8))
    ax.text(0.5, y + h / 2, text, ha="center", va="center", fontsize=10.5, color="0.1")


box(0.80, "learned from z2's own last 5 months\n(this is where the attention works)", "0.4")
ax.text(0.5, 0.745, "+", ha="center", va="center", fontsize=16)
if SHARED:
    box(0.36, "one learned strength\n\nx\n\n( blue curve  +  orange curve )", "#5B3A8C", h=0.33)
    note = "The strength is the only number\nthe model learns about the gases.\nThe shape of the curves is fixed before training."
else:
    box(0.55, "strength of CO$_2$  x  blue curve", BLUE)
    ax.text(0.5, 0.495, "+", ha="center", va="center", fontsize=16)
    box(0.30, "strength of CH$_4$  x  orange curve", ORANGE)
    note = "The two strengths are the only numbers\nthe model learns about the gases.\nThe shape of the curves is fixed before training."
ax.text(0.5, 0.245 if not SHARED else 0.30, "=", ha="center", va="center", fontsize=16)
box(0.06 if not SHARED else 0.11, "next month's z2  (global state of the model)", "black", h=0.13, face="#F2F2F2")
ax.text(0.5, 0.0, note, ha="center", va="top", fontsize=9.5, color="0.25")
fig.suptitle("How CO$_2$ and CH$_4$ reach the model when their warming is computed beforehand with the ocean equation (example: historical + ssp245)", fontsize=13)
fig.savefig(X / ("how_ocean_curves_enter_shared.png" if SHARED else "how_ocean_curves_enter.png"), dpi=130)
i14, i00 = 2014 - 1850, 2100 - 1850
print("CO2 x%.2f (2014) x%.2f (2100); curve %.2f %.2f | CH4 %.0f %.0f ppb; curve %.2f %.2f" % (rows[0][2][i14], rows[0][2][i00], c["ocean_co2_K"][i14], c["ocean_co2_K"][i00], gas[i14, 1], gas[i00, 1], c["ocean_ch4_K"][i14], c["ocean_ch4_K"][i00]))
