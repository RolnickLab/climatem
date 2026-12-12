"""Figure: warming after a jump to 4x co2 if the model had a longer memory of its own global temperature.

Curves from long_memory_check.py (a plain fit to the training runs, co2 of this month). Left: fitted to the
greenhouse-gas run. Right: fitted to the usual runs. Shaded: middle 68 % from the uncertainty of the fitted numbers.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/plot_long_memory.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
c = np.load(HERE / "long_memory_curves.npz")
noresm = np.load(HERE / "runE" / "eval_abrupt-4xCO2" / "gmst_E_s1_300k.npz")["true_annual"][:30]
YEARS = np.arange(1, 31)
LINES = [("own past 5", "#0072B2", "5 months of its own temperature (as now)"),
         ("own past 120", "#D55E00", "120 months"),
         ("own past 240", "#009E73", "240 months")]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
for ax, group, title in ((axes[0], "greenhouse-gas run", "fitted to the greenhouse-gas run"),
                         (axes[1], "usual runs", "fitted to the usual runs")):
    ax.plot(YEARS, noresm, "-", color="#222222", lw=2.5, label="NorESM2-LM (test run)")
    for key, colour, label in LINES:
        ax.plot(YEARS, c[f"{group}|{key}"][:30], "-", color=colour, lw=2.2, label=label)
        if key != "own past 5":
            ax.fill_between(YEARS, c[f"{group}|{key}|low"][:30], c[f"{group}|{key}|high"][:30], color=colour, alpha=0.15, lw=0)
    ax.set_title(f"After a jump to 4x co2, {title}")
    ax.set_xlabel("years after the jump")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(alpha=0.3)
    ax.set_ylim(-2.8, 6.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax.legend(loc="lower center", fontsize=9.5, frameon=True, ncol=2, title="memory the fit may use")
axes[0].set_ylabel("warming of the global mean (K)")
fig.tight_layout()
fig.savefig(HERE / "long_memory_jump.png", dpi=150)
print("wrote", HERE / "long_memory_jump.png")
