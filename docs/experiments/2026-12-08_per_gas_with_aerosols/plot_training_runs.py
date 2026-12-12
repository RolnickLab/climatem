"""Picture of the NorESM2-LM runs the models are trained and tested on: what the model is given in each run
(CO2, CH4, aerosols) and what NorESM's global temperature does. Annual global means from the loader's cache.

Usage: python plot_training_runs.py <cache folder>
"""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D, X = sys.argv[1], Path(__file__).parent
BLUE, ORANGE, PURPLE = "#0072B2", "#D55E00", "#8E44AD"


def load(pattern):
    hits = sorted(glob.glob(f"{D}/{pattern}"))
    if len(hits) != 1:
        raise SystemExit(f"{pattern}: expected one file, found {len(hits)}")
    return np.load(hits[0])["data"].astype(np.float64)


def series(glob_pattern, spat_pattern, run=0):
    """Monthly (co2 kg, ch4 ppb, so2 global mean, ts global mean K) of one cached run."""
    g, s = load(glob_pattern)[run, :, :, 0, 0], load(spat_pattern)[run]
    w = np.cos(np.radians(np.linspace(-90, 90, s.shape[-2])))
    gm = (s.mean(-1) * w).sum(-1) / w.sum()  # (time, 3 [ts, bc, so2])
    return np.stack([g[:, 0], g[:, 1], gm[:, 2], gm[:, 0]], 1)


annual = lambda m: m[: len(m) // 12 * 12].reshape(-1, 12, m.shape[1]).mean(1)
V = "variables_ts_co2mass_ch4global_mmrbc_so2_scenarios"
hist = series("*scenarios_historical_channels_last*train+val_global.npz", "*scenarios_historical_channels_last*train+val_spatial.npz")
ssp = lambda i: series("*scenarios_ssp126_ssp245_channels_last*train+val_global.npz", "*scenarios_ssp126_ssp245_channels_last*train+val_spatial.npz", i)
ghg = series(f"*{V}_hist-GHG+ssp245-GHG_channels_last*global.npz", f"*{V}_hist-GHG+ssp245-GHG_channels_last*spatial.npz")
low = series(f"*{V}_ssp370-lowNTCF_channels_last*global.npz", f"*{V}_ssp370-lowNTCF_channels_last*spatial.npz")
s370 = series("*scenarios_ssp370_channels_last*test_global.npz", "*scenarios_ssp370_channels_last*test_spatial.npz")
x4 = series("*abrupt-4xCO2*test_global_x4.npz", "*abrupt-4xCO2*test_spatial_x4.npz")

h = annual(hist)
base = h[:30].mean(0)  # 1850-1879 of the historical run


def rel(a):  # CO2 and aerosols as multiples of the 1850 level, CH4 in ppb, temperature as change since 1850-1879
    return np.stack([a[:, 0] / base[0], a[:, 1], a[:, 2] / base[2], a[:, 3] - base[3]], 1)


join = lambda b: rel(np.concatenate([h, annual(b)]))
ROWS = [
    ("historical + ssp126", "the past, then strong cuts", join(ssp(0)), 1850, 0),
    ("historical + ssp245", "the past, then a middle path", join(ssp(1)), 1850, 0),
    ("hist-GHG + ssp245-GHG", "the same gases as above,\nbut aerosols stay as in 1850", rel(annual(ghg)), 1850, 1),
    ("historical + ssp370-lowNTCF", "gases as in ssp370,\nbut the air gets cleaner (to 2054)", join(low), 1850, 1),
    ("historical + ssp370", "the past, then high emissions", join(s370), 1850, 2),
    ("abrupt-4xCO2", "CO$_2$ jumps to 4x and stays;\nnothing else changes", rel(annual(x4)), 1, 2),
]
GROUPS = [
    ("TRAINING\nevery model", "#E8F1F8"),
    ("TRAINING\nthe two\nextra runs\n(only in\nsome models)", "#FDEBD8"),
    ("TEST\nnever trained on", "#EEEEEE"),
]
COLS = [("CO$_2$ [x the 1850 level]", BLUE), ("CH$_4$ [ppb]", ORANGE), ("aerosols (SO$_2$) [x 1850]", PURPLE), ("NorESM temperature [K]", "black")]

fig, axes = plt.subplots(len(ROWS), 4, figsize=(15, 10.5), sharey="col")
fig.subplots_adjust(left=0.30, right=0.985, top=0.93, bottom=0.05, hspace=0.32, wspace=0.22)
for r, (name, words, a, x0, grp) in enumerate(ROWS):
    yrs = x0 + np.arange(len(a))
    for c, (title, colour) in enumerate(COLS):
        ax = axes[r, c]
        ax.plot(yrs, a[:, c], color=colour, lw=1.2 if c == 3 else 2)
        if x0 == 1850:
            ax.set_xlim(1850, 2100)
            ax.axvline(2015, color="0.8", lw=0.8, zorder=0)
            ax.set_xticks([1850, 1950, 2015, 2100])
        else:
            ax.set_xlim(1, 86)
            ax.set_xticks([1, 30, 60, 86])
            ax.set_xlabel("years after the jump", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if r == 0:
            ax.set_title(title, fontsize=11, color=colour)
    box = axes[r, 0].get_position()
    fig.patches.append(plt.Rectangle((0.008, box.y0 - 0.012), 0.275, box.height + 0.024, transform=fig.transFigure, color=GROUPS[grp][1], zorder=0))
    fig.text(0.105, box.y0 + box.height * 0.72, name, fontsize=11.5, weight="bold", va="center")
    fig.text(0.105, box.y0 + box.height * 0.28, words, fontsize=9.5, va="center", color="0.25")
for grp, (label, _) in enumerate(GROUPS):
    rows = [r for r, row in enumerate(ROWS) if row[4] == grp]
    y0, y1 = axes[rows[-1], 0].get_position().y0, axes[rows[0], 0].get_position().y1
    fig.text(0.055, (y0 + y1) / 2, label, fontsize=10, weight="bold", ha="center", va="center", color="0.2")
note = dict(fontsize=8.5, color=PURPLE, ha="center", va="bottom")
axes[2, 2].annotate("flat: only the gases act", (1975, axes[2, 2].get_ylim()[1] * 0.45), **note)
axes[3, 2].annotate("falls while\nthe gases rise", (1895, axes[3, 2].get_ylim()[1] * 0.62), **note)
fig.suptitle("NorESM2-LM runs used for training and for testing: what the model is given, and what NorESM does", fontsize=13)
fig.savefig(X / "training_runs.png", dpi=130)
print("wrote", X / "training_runs.png")
for name, _, a, x0, _ in ROWS:
    print(f"{name:30s} years {len(a):3d}  CO2 x{a[0,0]:.2f}->{a[-1,0]:.2f}  CH4 {a[0,1]:.0f}->{a[-1,1]:.0f}  SO2 x{a[:30,2].mean():.2f}->max {a[:,2].max():.2f}->{a[-1,2]:.2f}  T {a[-10:,3].mean():+.2f}")
