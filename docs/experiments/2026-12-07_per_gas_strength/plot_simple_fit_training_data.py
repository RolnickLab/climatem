"""Figure for the check without training: NorESM2-LM's global warming in the two training scenarios next to the
ocean model's answer to CO2 alone and to CH4 alone (curves written by simple_fit_training_data.py).

Usage: python plot_simple_fit_training_data.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

X = Path(__file__).parent
d = np.genfromtxt(X / "simple_fit_training_data_curves.csv", delimiter=",", names=True)
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#777777"

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, ssp in zip(axes, (126, 245)):
    r = d[d["ssp"] == ssp]
    y = r["year"]
    ax.axvspan(2015, 2100, color="0.95", zorder=0)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.plot(y, r["noresm_K"], color="black", lw=1.2, label="NorESM2-LM, global mean temperature")
    ax.plot(y, r["ocean_co2_K"], color=BLUE, lw=2, label="the ocean equation: warming from CO$_2$ alone")
    ax.plot(y, r["ocean_ch4_K"], color=ORANGE, lw=2, label="the ocean equation: warming from CH$_4$ alone")
    ax.plot(y, r["ocean_co2_K"] + r["ocean_ch4_K"], color=GREY, lw=1.5, ls="--", label="the two together")
    ax.set_title(f"historical + ssp{ssp}", fontsize=12)
    ax.set_xlabel("year")
    ax.set_xlim(1850, 2100)
    ax.text(2018, ax.get_ylim()[0] + 0.05, "scenario", color="0.4", fontsize=9, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("change since 1850-1879 [K]")
axes[0].legend(frameon=False, fontsize=10, loc="upper left")
fig.suptitle("Training data: what NorESM does, and what CO$_2$ and CH$_4$ alone would do", fontsize=13)
fig.tight_layout()
fig.savefig(X / "simple_fit_training_data.png", dpi=140)
print("wrote", X / "simple_fit_training_data.png")
