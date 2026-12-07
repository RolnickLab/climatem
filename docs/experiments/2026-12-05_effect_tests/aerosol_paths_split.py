"""av2: which input carries the cooling in the test with aerosols alone - the aerosol maps or the slow ocean number?

The models with the ocean response to aerosols read the aerosols twice: as maps (black carbon and SO2 above every
region) and as one slow number per aerosol (the 3-layer ocean's answer to the global mean of the map). Here each is
switched on alone, for 1929-2014 with CO2 and CH4 at 1850:
- "both"      : historical maps and the historical slow number (scenario aeronly)
- "maps only" : historical maps, slow number at zero (scenario mapsonly)
- "slow only" : maps of 1850, historical slow number (scenario slowonly)
Each is shown as the difference to the rollout where both are at 1850 (scenario ctrl1850).

Writes aerosol_paths_split.png (1728 x 590) and aerosol_paths_split.csv.

Usage: python aerosol_paths_split.py <results root> <statistics .npy> "label=run folder prefix:seed,seed" ...
"""

import csv
import glob
import sys
from pathlib import Path

import cartopy.io.shapereader as shp
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402

X = Path(__file__).parent
root, stats_file = Path(sys.argv[1]), sys.argv[2]
GROUPS = []
for a in sys.argv[3:]:
    label, spec = a.split("=")
    GROUPS.append((label, spec.split(":")[0], [int(s) for s in spec.split(":")[1].split(",")]))
NSIDE, NPIX, LAGS = 16, 3072, 5
YEARS = np.arange(1930, 2015)  # the rollout starts in June 1929, so 1930 is its first full year
STD = float(np.asarray(np.load(stats_file, allow_pickle=True).item()["target"]["std"]).ravel()[0])
CACHE = X / "pattern_cache"

theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
lat, lon = 90 - np.degrees(theta), np.degrees(phi)
lon180 = ((lon + 180) % 360) - 180
land_geom = prep(unary_union(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries())))
land = np.array([land_geom.contains(Point(lo, la)) for lo, la in zip(lon180, lat)])
REGIONS = {
    "Europe and North America (land, 30-65N)": land & (lat > 30) & (lat < 65) & (lon180 > -130) & (lon180 < 40),
    "whole globe": np.ones(NPIX, bool),
}


def rollout_annual(run_folder, scenario):
    """Annual-mean map of the rollout (mean over particles), kelvin, for 1930-2014."""
    cache = CACHE / f"annual_{run_folder.parent.name}_{scenario}.npy"
    if cache.exists():
        return np.load(cache)
    rdir = Path(sorted(glob.glob(str(run_folder / "rollouts" / f"*_{scenario}")))[-1])
    out = np.zeros((len(YEARS), NPIX))
    for i in range(len(YEARS)):
        first = 12 * (i + 1) - LAGS  # rollout step t is month t + 5 counted from January 1929
        for t in range(first, first + 12):
            out[i] += np.load(rdir / f"trajectory_iteration_{t}.npy").reshape(-1, NPIX).mean(0)
    out = out / 12 * STD
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="valid")  # noqa: E731
nor = np.load(CACHE / "noresm_hist_aer_annual.npy")  # written by region_so2_vs_cooling.py: (3 members, years, npix)
PARTS = [("both", "custom-aeronly", "#141414"), ("maps only", "custom-mapsonly", "#0072B2"),
         ("slow number only", "custom-slowonly", "#D55E00")]
a, b = slice(1970 - 1930, 1990 - 1930), slice(1995 - 1930, 2015 - 1930)
xs = YEARS[2:-2]
rows = [["model", "region", "inputs switched on", "seed", "1970-89", "1995-2014", "change"]]
fig, axes = plt.subplots(len(GROUPS), len(REGIONS), figsize=(17.28, 5.9), dpi=200, sharex=True, squeeze=False)
for i, (label, tag, seeds) in enumerate(GROUPS):
    eff = {}
    for s in seeds:
        folder = Path(sorted(glob.glob(str(root / f"{tag}_seed{s}" / "VALID_AUG_100*")))[0])
        ctrl = rollout_annual(folder, "custom-ctrl1850")
        for name, scen, _ in PARTS:
            eff[name, s] = rollout_annual(folder, scen) - ctrl
    for j, (rname, mask) in enumerate(REGIONS.items()):
        ax = axes[i, j]
        truth = nor[:, :, mask].mean(2)
        ax.fill_between(xs, np.min([smooth(m) for m in truth], 0), np.max([smooth(m) for m in truth], 0),
                        color="#bbbbbb", alpha=0.55, lw=0)
        ax.plot(xs, smooth(truth.mean(0)), color="#888888", lw=3.4)
        t = truth.mean(0)
        rows.append([label, rname, "NorESM2-LM aerosol-only run", "", f"{t[a].mean():.2f}", f"{t[b].mean():.2f}",
                     f"{t[b].mean() - t[a].mean():+.2f}"])
        for name, _, color in PARTS:
            per_seed = np.stack([eff[name, s][:, mask].mean(1) for s in seeds])
            sm = np.stack([smooth(v) for v in per_seed])
            ax.fill_between(xs, sm.min(0), sm.max(0), color=color, alpha=0.16, lw=0)
            ax.plot(xs, sm.mean(0), color=color, lw=2.4)
            for s, v in zip(seeds, per_seed):
                rows.append([label, rname, name, str(s), f"{v[a].mean():.2f}", f"{v[b].mean():.2f}",
                             f"{v[b].mean() - v[a].mean():+.2f}"])
        ax.axhline(0, color="#555555", lw=0.8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=11)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title(rname, fontsize=14, color="#141414")
        if j == 0:
            ax.set_ylabel(f"{label}\ntemperature change [K]", fontsize=11.5)
        if i == len(GROUPS) - 1:
            ax.set_xlabel("year", fontsize=12)
handles = [
    Line2D([], [], color="#888888", lw=3.4, label="NorESM2-LM aerosol-only run (band: its 3 members)"),
    Line2D([], [], color="#141414", lw=2.4, label="model, maps and slow number both on"),
    Line2D([], [], color="#0072B2", lw=2.4, label="model, aerosol maps only"),
    Line2D([], [], color="#D55E00", lw=2.4, label="model, slow ocean number only"),
    Patch(color="#141414", alpha=0.16, label="range of the 3 seeds"),
]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(X / "aerosol_paths_split.png", facecolor="white")
with open(X / "aerosol_paths_split.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows:
    print(" | ".join(r))
print("wrote", X / "aerosol_paths_split.png")
