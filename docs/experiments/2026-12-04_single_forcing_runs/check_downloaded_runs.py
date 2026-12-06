"""Check the downloaded NorESM2-LM single-forcing runs against the runs already used for training.

Reads only the small fields (ts, co2mass, ch4global), member r1: month count, gaps in the time axis, grid, and the
annual global means. Writes global_means.npz and a figure with one panel per quantity.
Usage: python check_downloaded_runs.py <CMIP6 root of the standard runs> <CMIP6 root of the extra runs> <out dir>
"""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

std_root, extra_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
RUNS = {  # label: list of (root, activity, experiment) joined in time
    "historical + ssp245": [(std_root, "CMIP", "historical"), (std_root, "ScenarioMIP", "ssp245")],
    "historical + ssp370": [(std_root, "CMIP", "historical"), (std_root, "ScenarioMIP", "ssp370")],
    "hist-GHG + ssp245-GHG": [(extra_root, "DAMIP", "hist-GHG"), (extra_root, "DAMIP", "ssp245-GHG")],
    "ssp370-lowNTCF": [(extra_root, "AerChemMIP", "ssp370-lowNTCF")],
}
GRID = {"ts": "gn", "co2mass": "gm", "ch4global": "gm"}


def series(parts, var):
    files = []
    for root, activity, exp in parts:
        d = root / activity / "NCC" / "NorESM2-LM" / exp / "r1i1p1f1" / "Amon" / var / GRID[var]
        files += sorted(glob.glob(f"{d}/**/*.nc", recursive=True))
    ds = xr.open_mfdataset(files, use_cftime=True)
    da = ds[var]
    if "lat" in da.dims:
        shape = (da.sizes["lat"], da.sizes["lon"])
        da = da.weighted(np.cos(np.deg2rad(da.lat))).mean(("lat", "lon"))
    else:
        shape = None
    da = da.compute()
    years = np.array([t.year for t in da.time.values])
    months = np.array([t.year * 12 + t.month for t in da.time.values])
    gaps = int((np.diff(months) != 1).sum())
    ann = np.array([da.values[years == y].mean() for y in np.unique(years)])
    return np.unique(years), ann, len(years), gaps, shape


res = {}
for label, parts in RUNS.items():
    for var in GRID:
        y, a, n, gaps, shape = series(parts, var)
        res[(label, var)] = (y, a)
        print(f"{label:24s} {var:10s} {y[0]}-{y[-1]} months={n} gaps={gaps} grid={shape} first={a[0]:.5g} last={a[-1]:.5g}")

np.savez(out / "global_means.npz", **{f"{k[0]}|{k[1]}|{w}": v[i] for k, v in res.items() for i, w in enumerate(("years", "annual"))})

COL = {"historical + ssp245": "#0072B2", "historical + ssp370": "#D55E00", "hist-GHG + ssp245-GHG": "#009E73",
       "ssp370-lowNTCF": "#AA3377"}
TITLES = {"ts": "Global surface temperature (K above 1850-1900)",
          "co2mass": "CO2 in the atmosphere (relative to 1850)", "ch4global": "Methane (ppb)"}
fig, axes = plt.subplots(1, 3, figsize=(17.28, 5.4), dpi=160)
base = res[("historical + ssp245", "ts")]
ts0 = base[1][(base[0] >= 1850) & (base[0] <= 1900)].mean()
co2_0 = res[("historical + ssp245", "co2mass")][1][0]
for ax, var in zip(axes, GRID):
    for label in RUNS:
        y, a = res[(label, var)]
        val = a - ts0 if var == "ts" else (a / co2_0 if var == "co2mass" else a)
        ax.plot(y, val, color=COL[label], lw=2 if "GHG" in label or "low" in label else 1.3, label=label)
    ax.set_title(TITLES[var], fontsize=11, loc="left")
    ax.set_xlabel("year")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(out / "new_runs_global_means.png")
print("wrote", out / "new_runs_global_means.png")
