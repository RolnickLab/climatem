"""ad2: what the aerosols alone do to global temperature, 1929-2014 - model against NorESM2-LM hist-aer.

NorESM: hist-aer (only aerosol emissions change, greenhouse gases at 1850), three members, global-mean surface
temperature relative to each member's own 1850-1900 mean.
Model: rollout with the historical aerosol maps minus rollout with the maps of 1850 repeated; CO2 and CH4 are held at
1850 in both, and both start from the same state. See build_aerosol_only_scenario.py.

Usage: python aerosol_only_effect.py <CMIP6 root with DAMIP/hist-aer> "label=tag:seeds" ...
       (reads rollouts_aerosol_only/gmst_<tag>_s<seed>_{aer,ctrl}.npz written by scripts/evaluate_4xco2_rollout.py)
"""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# optional: --suffix=_name appends to every output file name, --colors=#hex,#hex,... sets one colour per group
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
COLORS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--colors=")), None)
sys.argv = [a for a in sys.argv if not a.startswith(("--suffix=", "--colors="))]
X = Path(__file__).parent
R = X / "rollouts_aerosol_only"
MEM = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
YEARS = np.arange(1929, 2015)
truth_file = X / "noresm_aerosol_only.npz"
if not truth_file.exists():
    res = {}
    for m in MEM:
        d = Path(sys.argv[1]) / "DAMIP" / "NCC" / "NorESM2-LM" / "hist-aer" / m / "Amon" / "ts" / "gn"
        ds = xr.open_mfdataset(sorted(glob.glob(f"{d}/**/*.nc", recursive=True)), use_cftime=True)
        da = ds["ts"].weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon")).compute()
        yrs = np.array([t.year for t in da.time.values])
        res[m] = np.array([da.values[yrs == y].mean() for y in range(1850, 2015)])
    np.savez(truth_file, years=np.arange(1850, 2015), **res)
t = np.load(truth_file)
members = [t[m][79:] - t[m][:51].mean() for m in MEM]  # 1929-2014 relative to the member's own 1850-1900
truth = np.mean(members, 0)
early, mid, late = slice(0, 20), slice(41, 61), slice(66, 86)  # 1929-48, 1970-89, 1995-2014
print("NorESM2-LM hist-aer, global mean relative to 1850-1900 (K):")
for name, v in list(zip(MEM, members)) + [("mean of 3", truth)]:
    print(f"  {name:10s}: 1929-48 {v[early].mean():+.2f}  1970-89 {v[mid].mean():+.2f}  1995-2014 {v[late].mean():+.2f}")

COLS = COLORS or ["#AA3377", "#0072B2", "#009E73", "#D55E00", "#E69F00"]
groups = []
for arg in sys.argv[2:]:
    label, spec = arg.split("=")
    tag, seeds = spec.split(":")
    groups.append((label, tag, [int(s) for s in seeds.split(",")]))
smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="valid")  # noqa: E731
fig, axes = plt.subplots(1, len(groups), figsize=(5.76 * len(groups), 5.2), dpi=160, sharey=True, squeeze=False)
rows = ["set,seed,effect_1929_48,effect_1970_89,effect_1995_2014,level_with_1850_maps_1995_2014"]
for ax, col, (label, tag, seeds) in zip(axes[0], COLS, groups):
    lo, hi = np.min([smooth(m) for m in members], 0), np.max([smooth(m) for m in members], 0)
    ax.fill_between(YEARS[2:-2], lo, hi, color="#bbbbbb", alpha=0.6, lw=0)
    ax.plot(YEARS[2:-2], smooth(truth), color="black", lw=3.2)
    for s, ls in zip(seeds, ["-", (0, (1, 1.5)), (0, (6, 1.6, 1.2, 1.6))]):
        aer = np.load(R / f"gmst_{tag}_s{s}_aer.npz")["pred_annual"][:86]
        ctrl = np.load(R / f"gmst_{tag}_s{s}_ctrl.npz")["pred_annual"][:86]
        d = aer - ctrl
        n = len(d)
        ax.plot(YEARS[2 : n - 2], smooth(d), color=col, lw=2.4, ls=ls)
        print(f"{label:32s} seed {s}: effect of the maps 1929-48 {d[early].mean():+.2f}  1970-89 {d[mid].mean():+.2f}  "
              f"1995-2014 {d[late].mean():+.2f}   | rollout with 1850 maps, 1995-2014 level {ctrl[late].mean():+.2f} K")
        rows.append(f"{label},{s},{d[early].mean():.3f},{d[mid].mean():.3f},{d[late].mean():.3f},{ctrl[late].mean():.3f}")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_title(label, fontsize=13)
    ax.set_xlabel("year", fontsize=12)
    ax.grid(alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0][0].set_ylabel("temperature change from aerosols alone [K], 5-year mean", fontsize=11)
handles = [
    Line2D([], [], color="black", lw=3.2, label="NorESM2-LM aerosol-only run, mean of 3 members"),
    plt.Rectangle((0, 0), 1, 1, color="#bbbbbb", alpha=0.6, label="NorESM2-LM, range of the 3 members"),
    Line2D([], [], color="#555555", lw=2.4, label="model, one line per seed"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(X / f"aerosol_only_effect{SUFFIX}.png", facecolor="white")
(X / f"aerosol_only_numbers{SUFFIX}.csv").write_text("\n".join(rows) + "\n")
print("wrote", X / f"aerosol_only_effect{SUFFIX}.png")
