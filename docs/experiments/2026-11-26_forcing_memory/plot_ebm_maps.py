"""FaIR ocean timing with and without the aerosol maps: 4xCO2 (held out) and ssp370, plus the maps-held-at-2015 test.

Figure 1 (gmst_ebm_maps_vs_nomaps.png): same three panels as plot_three_variants.py.
Figure 2 (gmst_ebm_maps_frozen.png): one panel per seed, ssp370 with the real maps and with the maps held at 2015.

Run from the repo root: python docs/experiments/2026-11-26_forcing_memory/plot_ebm_maps.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

X = Path(__file__).parent
INK = "#141414"
GREEN, PURPLE, ORANGE = "#009E73", "#AA3377", "#D55E00"
RUNS = [
    ("ocean timing, no aerosol maps", GREEN, X / "rollouts_ebm", "gmst_ebm_s{s}_{t}.npz", (1, 2, 3)),
    ("ocean timing + aerosol maps", PURPLE, X / "rollouts_ebm_maps", "gmst_mapebm_s{s}_{t}.npz", (1, 3, 4)),
]
STYLE = {1: "-", 2: (0, (5, 2.2)), 3: (0, (1, 1.5)), 4: (0, (6, 1.6, 1.2, 1.6))}
WIDTH = {1: 2.4, 2: 2.4, 3: 3.0, 4: 2.4}


def spread(ys, gap):
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out - (out[order] - np.array(ys)[order]).mean()


def style_axis(ax):
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=12, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


fig, axes = plt.subplots(1, 3, figsize=(17.28, 5.9), gridspec_kw={"width_ratios": [1.0, 1.25, 1.45]})
PANELS = [("4x", 1, 15, 15.6, 16.6), ("4x", 1, None, 87.5, 92.5), ("370", 2015, None, 2102, 2106.5)]
for ax, (test, x0, n_show, x_tag, x_max) in zip(axes, PANELS):
    ends, truth = [], None
    for label, col, folder, pat, seeds in RUNS:
        for s in seeds:
            f = folder / pat.format(s=s, t=test)
            if not f.exists():
                print("missing", f)
                continue
            d = np.load(f)
            p, t = d["pred_annual"][:n_show], d["true_annual"][:n_show]
            x = x0 + np.arange(len(p))
            truth = (x, t)
            ax.plot(x, p, color=col, ls=STYLE[s], lw=WIDTH[s], zorder=3)
            ends.append((x[-1], float(p[-1]), col, s))
    ax.plot(*truth, color="black", lw=3.4, zorder=2)
    lo, hi = ax.get_ylim()
    for (xe, ye, col, s), yt in zip(ends, spread([e[1] for e in ends], (hi - lo) / 17)):
        ax.plot([xe, x_tag], [ye, yt], color=col, lw=1.0, zorder=3)
        ax.text(x_tag, yt, str(s), ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=1.8))
    ax.set_xlim(x0 - (0.4 if n_show else 1.5), x_max)
    style_axis(ax)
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
handles += [Line2D([], [], color="#555555", ls=STYLE[s], lw=WIDTH[s], label=f"seed {s}") for s in (1, 2, 3, 4)]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=13.5, handlelength=3.0,
           columnspacing=1.8, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.925))
out = X / "gmst_ebm_maps_vs_nomaps.png"
fig.savefig(out, dpi=160, facecolor="white")
print("saved", out)

# Figure 2: maps held at their 2015 values
seeds = [s for s in (1, 3, 4) if (X / "rollouts_ebm_maps" / f"gmst_mapebm_s{s}_370frozen.npz").exists()]
if seeds:
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.76 * len(seeds), 5.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], seeds):
        a = np.load(X / "rollouts_ebm_maps" / f"gmst_mapebm_s{s}_370.npz")
        b = np.load(X / "rollouts_ebm_maps" / f"gmst_mapebm_s{s}_370frozen.npz")
        x = 2015 + np.arange(len(a["pred_annual"]))
        ax.plot(x, a["true_annual"], color="black", lw=3.2, zorder=2)
        ax.plot(x, a["pred_annual"], color=PURPLE, lw=2.6, zorder=3)
        ax.plot(x[: len(b["pred_annual"])], b["pred_annual"], color=ORANGE, lw=2.6, zorder=3)
        ax.set_title(f"seed {s}", fontsize=14, color=INK)
        ax.set_xlabel("year", fontsize=12.5, color=INK)
        style_axis(ax)
    axes[0][0].set_ylabel("global mean warming, ssp370 [K]", fontsize=12.5, color=INK)
    handles = [Line2D([], [], color="black", lw=3.2, label="NorESM2-LM"),
               Line2D([], [], color=PURPLE, lw=5, label="model, real aerosol maps"),
               Line2D([], [], color=ORANGE, lw=5, label="same model, aerosol maps held at 2015")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=13.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = X / "gmst_ebm_maps_frozen.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print("saved", out)
