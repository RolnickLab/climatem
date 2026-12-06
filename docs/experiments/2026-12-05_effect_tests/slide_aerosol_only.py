"""Slide figure for ad2/ag3 (1728 x 590): cooling from aerosols alone over time, one panel per model set, and the
cooling by latitude in 1995-2014. Reads what aerosol_only_effect.py and pattern_aerosol_only.py wrote.

Usage: python slide_aerosol_only.py "label=tag:seeds" ...   (tag as in rollouts_aerosol_only/gmst_<tag>_s<seed>_*.npz)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# optional: --suffix=_name appends to every output file name, --colors=#hex,#hex,... sets one colour per group
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
COLORS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--colors=")), None)
sys.argv = [a for a in sys.argv if not a.startswith(("--suffix=", "--colors="))]
X = Path(__file__).parent
R = X / "rollouts_aerosol_only"
MEM = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
YEARS = np.arange(1929, 2015)
COLS = COLORS or ["#AA3377", "#0072B2", "#009E73", "#D55E00", "#E69F00"]
STYLES = ["-", (0, (1, 1.5)), (0, (6, 1.6, 1.2, 1.6))]
P = "1995-2014"
groups = []
for arg in sys.argv[1:]:
    label, spec = arg.split("=")
    tag, seeds = spec.split(":")
    groups.append((label, tag, [int(s) for s in seeds.split(",")]))

t = np.load(X / "noresm_aerosol_only.npz")
members = [t[m][79:] - t[m][:51].mean() for m in MEM]
truth = np.mean(members, 0)
maps = np.load(X / f"pattern_aerosol_only_maps{SUFFIX}.npz")
nor = np.load(X / "pattern_cache" / "noresm_hist_aer.npz")
lat = maps["lat"]
edges = np.linspace(-90, 90, 19)
mid = 0.5 * (edges[:-1] + edges[1:])
smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="valid")  # noqa: E731
zonal = lambda m: np.array([m[(lat >= a) & (lat < b)].mean() for a, b in zip(edges[:-1], edges[1:])])  # noqa: E731

n = len(groups)
fig, axes = plt.subplots(1, n + 1, figsize=(17.28, 5.9), dpi=200, gridspec_kw={"width_ratios": [1.0] * n + [0.8]})
for ax, col, (label, tag, seeds) in zip(axes[:n], COLS, groups):
    lo, hi = np.min([smooth(m) for m in members], 0), np.max([smooth(m) for m in members], 0)
    ax.fill_between(YEARS[2:-2], lo, hi, color="#bbbbbb", alpha=0.6, lw=0)
    ax.plot(YEARS[2:-2], smooth(truth), color="black", lw=3.2)
    for s, ls in zip(seeds, STYLES):
        d = np.load(R / f"gmst_{tag}_s{s}_aer.npz")["pred_annual"][:86] - np.load(R / f"gmst_{tag}_s{s}_ctrl.npz")["pred_annual"][:86]
        ax.plot(YEARS[2 : len(d) - 2], smooth(d), color=col, lw=2.4, ls=ls)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_ylim(-1.05, 0.2)
    ax.set_title(f"model {label}", fontsize=14)
    ax.set_xlabel("year", fontsize=12)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("global temperature change from aerosols alone [K]", fontsize=12)
for ax in axes[1:n]:
    ax.set_yticklabels([])
ax = axes[n]
zm = np.array([zonal(nor[f"{m}|{P}"]) for m in MEM])
ax.fill_betweenx(mid, zm.min(0), zm.max(0), color="#bbbbbb", alpha=0.6, lw=0)
ax.plot(zonal(maps[f"NorESM|{P}"]), mid, color="black", lw=3.2)
for col, (label, tag, seeds) in zip(COLS, groups):
    for s, ls in zip(seeds, STYLES):
        ax.plot(zonal(maps[f"{label}|{s}|{P}"]), mid, color=col, lw=2.0, ls=ls)
ax.axvline(0, color="#555555", lw=0.8)
ax.set_title(f"by latitude, {P}", fontsize=14)
ax.set_xlabel("temperature change [K]", fontsize=12)
ax.set_ylabel("latitude", fontsize=12)
ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
ax.grid(alpha=0.3)
for a in axes:
    a.tick_params(labelsize=11)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
handles = [
    Line2D([], [], color="black", lw=3.2, label="NorESM2-LM aerosol-only run, mean of 3 members"),
    plt.Rectangle((0, 0), 1, 1, color="#bbbbbb", alpha=0.6, label="range of the 3 members"),
] + [Line2D([], [], color="#555555", lw=2.4, label="model, one line per seed (training set in the panel title)")]
fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(X / f"aerosol_only_slide{SUFFIX}.png", facecolor="white")
print("wrote", X / f"aerosol_only_slide{SUFFIX}.png")
