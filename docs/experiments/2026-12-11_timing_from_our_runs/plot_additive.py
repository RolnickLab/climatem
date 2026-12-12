"""Figure: warming after a jump to 4x co2 for three ways to split the co2 effect over the look-backs.

Curves from additive_check.py (a plain fit to the training runs). The three coloured lines fit the training runs
equally well (miss of next month's temperature 0.107 to 0.108 K each). Left: fitted to the greenhouse-gas run.
Right: fitted to the usual runs.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/plot_additive.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
c = np.load(HERE / "additive_curves.npz")
noresm = np.load(HERE / "runE" / "eval_abrupt-4xCO2" / "gmst_E_s1_300k.npz")["true_annual"][:30]
YEARS = np.arange(1, 31)
LINES = [("all on this month", "#0072B2", "all on this month"),
         ("all on 60 months ago", "#D55E00", "all on 60 months ago"),
         ("the same number on all seven", "#009E73", "evenly over the seven look-backs")]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
for ax, group, title in ((axes[0], "greenhouse-gas run", "fitted to the greenhouse-gas run"),
                         (axes[1], "usual runs", "fitted to the usual runs")):
    ax.plot(YEARS, noresm, "-", color="#222222", lw=2.5, label="NorESM2-LM (test run)")
    for key, colour, label in LINES:
        ax.plot(YEARS, c[f"{group}|{key}"][:30], "-", color=colour, lw=2.2, label=label)
    ax.set_title(f"After a jump to 4x co2, {title}", fontsize=11.5)
    ax.set_xlabel("years after the jump")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(alpha=0.3)
    ax.set_ylim(-2.4, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.legend(loc="lower center", fontsize=9.5, frameon=True, ncol=2, columnspacing=1.2,
              title="which past co2 the warming is put on")
axes[0].set_ylabel("warming of the global mean (K)")
fig.suptitle("The three coloured lines fit the training runs equally well. They differ only after a jump.", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "additive_jump.png", dpi=150)
print("wrote", HERE / "additive_jump.png")

# Second figure: the same additive form on the model's own temperature (co2 read at this month).
LINES_T = [("own temperature, 5 months only", "#0072B2", "its last 5 months only (as now)"),
           ("own temperature, averages", "#D55E00", "plus four learned numbers for 6 to 120 months back")]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
for ax, group, title in ((axes[0], "greenhouse-gas run", "fitted to the greenhouse-gas run"),
                         (axes[1], "usual runs", "fitted to the usual runs")):
    ax.plot(YEARS, noresm, "-", color="#222222", lw=2.5, label="NorESM2-LM (test run)")
    for key, colour, label in LINES_T:
        ax.plot(YEARS, c[f"{group}|{key}"][:30], "-", color=colour, lw=2.2, label=label)
        if key.endswith("averages"):
            ax.fill_between(YEARS, c[f"{group}|{key}|low"][:30], c[f"{group}|{key}|high"][:30], color=colour, alpha=0.15,
                            lw=0)
    ax.set_title(f"After a jump to 4x co2, {title}", fontsize=11.5)
    ax.set_xlabel("years after the jump")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(alpha=0.3)
    ax.set_ylim(-2.4, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.legend(loc="lower center", fontsize=9.5, frameon=True, ncol=1, title="own temperature the fit may look back at")
axes[0].set_ylabel("warming of the global mean (K)")
fig.suptitle("The same additive form on the model's own temperature. co2 is read at this month.", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "additive_temperature_jump.png", dpi=150)
print("wrote", HERE / "additive_temperature_jump.png")
