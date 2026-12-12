"""Figure: warming year by year after the jump to 4x co2.

Left: outside the model. NorESM2-LM (test run) against the fit that lets co2 heat come in at the speed with which
natural ups and downs fade (wobble_check.py, greenhouse-gas run, 5 months of own past).
Right: inside the model. The two trained formula models (run B) as trained, and the same two models with the whole
co2 share moved to "now" (scripts/rollout_dial.py), against NorESM2-LM.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/plot_jump.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-10_runs_A_to_D" / "eval_abrupt-4xCO2"
NOW = HERE / "now_test" / "eval_abrupt-4xCO2"
YEARS = np.arange(1, 21)
BLACK, ORANGE, BLUE = "#222222", "#D55E00", "#0072B2"

noresm = np.load(OLD / "gmst_B_s1_400k.npz")["true_annual"][:20]
fit = np.load(HERE / "wobble_jump_curves.npz")["greenhouse-gas run|5"][:240].reshape(20, 12).mean(1)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
ax = axes[0]
ax.plot(YEARS, noresm, "-", color=BLACK, lw=2.5, label="NorESM2-LM (test run, not used for the fit)")
ax.plot(YEARS, fit, "-", color=BLUE, lw=2.5, label="fit: co2 heat comes in as fast as natural ups and downs fade")
ax.set_title("Outside the model: a fit to the training runs")
ax = axes[1]
ax.plot(YEARS, noresm, "-", color=BLACK, lw=2.5, label="NorESM2-LM (test run)")
for seed in (1, 2):
    old = np.load(OLD / f"gmst_B_s{seed}_400k.npz")["pred_annual"][:20]
    ax.plot(YEARS, old, "-", color=ORANGE, lw=2, label="formula model as trained (2 seeds)" if seed == 1 else None)
    f = NOW / f"gmst_Bnow_s{seed}.npz"
    if f.exists():
        ax.plot(YEARS, np.load(f)["pred_annual"][:20], "-", color=BLUE, lw=2,
                label="same models, co2 read at this month only (2 seeds)" if seed == 1 else None)
ax.set_title("Inside the model: the two trained formula models")
for ax in axes:
    ax.set_xlabel("years after the jump to 4x co2")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.3)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylim(-2.6, 4.6)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.legend(loc="lower center", fontsize=9.5, frameon=True)
axes[0].set_ylabel("warming of the global mean (K)")
fig.tight_layout()
fig.savefig(HERE / "jump_timing.png", dpi=150)
print("wrote", HERE / "jump_timing.png")
