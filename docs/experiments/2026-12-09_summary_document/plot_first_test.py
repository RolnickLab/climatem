"""First result (24 Nov 2026): Shan's model and the attention version on abrupt-4xCO2 (held out) and on ssp370.

Reads the annual global means saved by scripts/evaluate_4xco2_rollout.py in ../2026-11-24_attention_vs_baseline/.
Usage: python plot_first_test.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

X = Path(__file__).parent
A = X.parent / "2026-11-24_attention_vs_baseline"
RUNS = [("Shan's model", "gmst_baseline.npz", "#D55E00"), ("attention version", "gmst_B2.npz", "#009E73")]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ax, folder, title, x0 in [
    (axes[0], "rollouts_4xco2", "abrupt-4xCO$_2$ (never used in training)", 1),
    (axes[1], "rollouts_ssp370", "ssp370 (the test scenario)", 2015),
]:
    truth = np.load(A / folder / RUNS[0][1])["true_annual"]
    yr = np.arange(len(truth)) + x0
    ax.plot(yr, truth, color="black", lw=1.6)
    ends = [("NorESM2-LM", truth[-5:].mean(), "black")]
    for name, f, c in RUNS:
        p = np.load(A / folder / f)["pred_annual"]
        ax.plot(yr[: len(p)], p, color=c, lw=2)
        ends.append((name, p[-5:].mean(), c))
    ends.sort(key=lambda e: e[1])
    gap = 0.17 * (ax.get_ylim()[1] - ax.get_ylim()[0]) / 3.2
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (name, _, c), y in zip(ends, ys):
        ax.text(yr[-1] + 0.012 * (yr[-1] - yr[0]) + 0.5, y, name, color=c, fontsize=10, va="center")
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel("years after the CO$_2$ jump" if x0 == 1 else "year")
    ax.set_xlim(yr[0], yr[-1] + 0.30 * (yr[-1] - yr[0]))
    ax.set_xticks([1, 20, 40, 60, 85] if x0 == 1 else [2015, 2040, 2060, 2080, 2100])
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("global mean warming [K]")
axes[0].set_ylim(0, None)
fig.tight_layout()
fig.savefig(X / "first_test.png", dpi=150)
