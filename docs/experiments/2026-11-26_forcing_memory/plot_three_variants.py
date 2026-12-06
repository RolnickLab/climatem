"""Global-mean warming of three model variants on both tests: abrupt-4xCO2 (held out) and ssp370 (in range).

Three panels: the first 15 years after quadrupling (where the variants differ in speed), all 85 years, and ssp370.
Colour = variant, line style = seed, and each line carries its seed number in a small tag at its right end.

Run from the repo root: python docs/experiments/2026-11-26_forcing_memory/plot_three_variants.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

X = Path(__file__).parent
INK = "#141414"
# (label, colour, folder, file pattern, 4xCO2 suffix per seed, ssp370 suffix)
RUNS = [
    ("Shan's MLP", "#0072B2", X / "rollouts_noaer_mlp_seeds", "gmst_MLP_no_maps_s{s}{sfx}.npz", {1: "", 2: "", 3: ""}, "_370"),
    ("fixed formula a·ln CO₂", "#D55E00", X / "rollouts_physics", "gmst_physics_s{s}_final{sfx}.npz", {1: "_4x", 2: "_4x"}, "_370"),
    ("FaIR ocean timing", "#009E73", X / "rollouts_ebm", "gmst_ebm_s{s}{sfx}.npz", {1: "_4x", 2: "_4x", 3: "_4x"}, "_370"),
]
STYLE = {1: "-", 2: (0, (5, 2.2)), 3: (0, (1, 1.5))}
WIDTH = {1: 2.4, 2: 2.4, 3: 3.0}


def spread(ys, gap):
    """Move tag heights apart so that neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    shift = (out[order] - np.array(ys)[order]).mean()
    return out - shift


fig, axes = plt.subplots(1, 3, figsize=(17.28, 5.9), gridspec_kw={"width_ratios": [1.0, 1.25, 1.45]})
# panel: (which test, x of the first value, last index shown or None, x where the tags sit, right x-limit)
PANELS = [("4x", 1, 15, 15.6, 16.6), ("4x", 1, None, 87.5, 92.5), ("370", 2015, None, 2102, 2106.5)]
for ax, (test, x0, n_show, x_tag, x_max) in zip(axes, PANELS):
    ends, truth = [], None
    for label, col, folder, pat, seeds4x, sfx370 in RUNS:
        for s, sfx4x in seeds4x.items():
            f = folder / pat.format(s=s, sfx=sfx4x if test == "4x" else sfx370)
            if not f.exists():
                print("missing", f)
                continue
            d = np.load(f)
            p, t = d["pred_annual"][:n_show], d["true_annual"][:n_show]
            x = x0 + np.arange(len(p))
            truth = (x, t)
            ax.plot(x, p, color=col, ls=STYLE[s], lw=WIDTH[s], zorder=3, solid_capstyle="round")
            ends.append((x[-1], float(p[-1]), col, s))
    ax.plot(*truth, color="black", lw=3.4, zorder=2)
    lo, hi = ax.get_ylim()
    tag_y = spread([e[1] for e in ends], (hi - lo) / 17)
    for (xe, ye, col, s), yt in zip(ends, tag_y):
        ax.plot([xe, x_tag], [ye, yt], color=col, lw=1.0, zorder=3)
        ax.text(x_tag, yt, str(s), ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=1.8))
    ax.set_xlim(x0 - (0.4 if n_show else 1.5), x_max)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=12, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_title("4×CO₂, first 15 years", fontsize=14, color=INK)
axes[1].set_title("4×CO₂, all 85 years (never seen in training)", fontsize=14, color=INK)
axes[2].set_title("ssp370 (inside the training range)", fontsize=14, color=INK)
axes[0].set_xlabel("year after quadrupling", fontsize=12.5, color=INK)
axes[1].set_xlabel("year after quadrupling", fontsize=12.5, color=INK)
axes[2].set_xlabel("year", fontsize=12.5, color=INK)
axes[0].set_ylabel("global mean warming [K]", fontsize=12.5, color=INK)
axes[0].set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
axes[1].set_xticks([1, 20, 40, 60, 85])

handles = [Line2D([], [], color="black", lw=3.4, label="NorESM2-LM")]
handles += [Line2D([], [], color=c, lw=5, label=lab) for lab, c, *_ in RUNS]
handles += [Line2D([], [], color="#555555", ls=STYLE[s], lw=WIDTH[s], label=f"seed {s}") for s in (1, 2, 3)]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=13.5, handlelength=2.6,
           columnspacing=2.0, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.925))
out = X / "gmst_three_variants_both_tests.png"
fig.savefig(out, dpi=160, facecolor="white")
print("saved", out)
