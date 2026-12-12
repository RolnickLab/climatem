"""Figure: run E (formula model trained with co2 and ch4 read at this month only) against run B and NorESM2-LM.

Left: warming year by year after the jump to 4x co2 (test run). Right: ssp370, yearly global mean warming.
Both runs at 300,000 iterations, seeds 1 and 2.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/plot_runE.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
B = HERE.parent / "2026-12-10_runs_A_to_D"
E = HERE / "runE"
BLACK, ORANGE, BLUE = "#222222", "#D55E00", "#0072B2"

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, test, n, x0, title in (
    (axes[0], "abrupt-4xCO2", 20, 1, "After a jump to 4x co2 (test run)"),
    (axes[1], "ssp370", 86, 2015, "ssp370 (test run)"),
):
    truth = np.load(E / f"eval_{test}" / "gmst_E_s1_300k.npz")["true_annual"][:n]
    x = x0 + np.arange(len(truth))
    ax.plot(x, truth, "-", color=BLACK, lw=2.5, label="NorESM2-LM")
    for seed in (1, 2):
        b = np.load(B / f"eval_{test}" / f"gmst_B_s{seed}_300k.npz")["pred_annual"][: len(x)]
        e = np.load(E / f"eval_{test}" / f"gmst_E_s{seed}_300k.npz")["pred_annual"][: len(x)]
        ax.plot(x, b, "-", color=ORANGE, lw=2, label="run B: model picks which past co2 value (2 seeds)" if seed == 1 else None)
        ax.plot(x, e, "-", color=BLUE, lw=2, label="run E: co2 of this month only (2 seeds)" if seed == 1 else None)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.42 * (hi - lo), hi)
    ax.legend(loc="lower center", fontsize=9.5, frameon=True)
axes[0].set_xlabel("years after the jump")
axes[0].set_xticks([1, 5, 10, 15, 20])
axes[1].set_xlabel("year")
axes[0].set_ylabel("warming of the global mean (K)")
fig.tight_layout()
fig.savefig(HERE / "runE_curves.png", dpi=150)
print("wrote", HERE / "runE_curves.png")
