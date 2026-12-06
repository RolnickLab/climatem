"""ag3: where the cooling from aerosols alone happens - model against NorESM2-LM hist-aer.

NorESM: hist-aer, three members, mean of a period minus the member's own 1850-1900 mean, on the 3072 equal-area pixels.
Model: rollout with the historical aerosol maps minus rollout with the 1850 maps (CO2 and CH4 at 1850 in both), mean
over the 20 particles and the months of the period, in kelvin.
Two periods: 1970-89 (the model still follows NorESM in the global mean) and 1995-2014 (it no longer does).
Writes pattern_aerosol_only_numbers.csv, pattern_aerosol_only_maps.npz and pattern_aerosol_only.png.

Usage: python pattern_aerosol_only.py <results root> <statistics .npy> <CMIP6 root with DAMIP/hist-aer> <out dir>
           "label=tag:seed,seed,..." ...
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
import xarray as xr  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402

from climatem.data_loader.healpix_remapping import remap_reg_to_healpix  # noqa: E402

# optional: --suffix=_name appends to every output file name, --colors=#hex,#hex,... sets one colour per group
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
COLORS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--colors=")), None)
sys.argv = [a for a in sys.argv if not a.startswith(("--suffix=", "--colors="))]
root, stats_file, cmip_root, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
GROUPS = {}
for arg in sys.argv[5:]:
    label, spec = arg.split("=")
    tag, seeds = spec.split(":")
    GROUPS[label] = (tag, [int(s) for s in seeds.split(",")])
NSIDE, NPIX, FIRST_YEAR, LAGS = 16, 3072, 1929, 5
PERIODS = {"1970-89": (1970, 1989), "1995-2014": (1995, 2014)}
MEM = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
STD = float(np.asarray(np.load(stats_file, allow_pickle=True).item()["target"]["std"]).ravel()[0])

theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
lat, lon = 90 - np.degrees(theta), np.degrees(phi)
lon180 = ((lon + 180) % 360) - 180
land_geom = prep(unary_union(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries())))
land = np.array([land_geom.contains(Point(lo, la)) for lo, la in zip(lon180, lat)])
REGIONS = {
    "globe": np.ones(NPIX, bool),
    "land": land,
    "ocean": ~land,
    "northern hemisphere": lat > 0,
    "southern hemisphere": lat < 0,
    "Arctic (north of 60N)": lat > 60,
    "30-60N": (lat > 30) & (lat <= 60),
    "tropics (30S-30N)": np.abs(lat) <= 30,
    "30-60S": (lat < -30) & (lat >= -60),
    "Europe and North America, land (30-65N, 130W-40E)": land & (lat > 30) & (lat < 65) & (lon180 > -130) & (lon180 < 40),
    "South and East Asia, land (5-45N, 65-125E)": land & (lat > 5) & (lat < 45) & (lon180 > 65) & (lon180 < 125),
}


def steps_of(period):
    a, b = PERIODS[period]
    return (a - FIRST_YEAR) * 12 - LAGS, (b + 1 - FIRST_YEAR) * 12 - LAGS  # rollout step t is month t + 5


def rollout_maps(run_folder, scenario):
    cache = out / "pattern_cache" / f"{run_folder.parent.name}_{scenario}.npz"
    if cache.exists():
        return dict(np.load(cache))
    rdir = Path(sorted(glob.glob(str(run_folder / "rollouts" / f"*_{scenario}")))[-1])
    res = {}
    for period in PERIODS:
        s0, s1 = steps_of(period)
        acc = np.zeros(NPIX)
        for t in range(s0, s1):
            acc += np.load(rdir / f"trajectory_iteration_{t}.npy").reshape(-1, NPIX).mean(0)
        res[period] = acc / (s1 - s0) * STD
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


def noresm_maps():
    cache = out / "pattern_cache" / "noresm_hist_aer.npz"
    if cache.exists():
        return dict(np.load(cache))
    res = {}
    for m in MEM:
        d = cmip_root / "DAMIP" / "NCC" / "NorESM2-LM" / "hist-aer" / m / "Amon" / "ts" / "gn"
        ds = xr.open_mfdataset(sorted(glob.glob(f"{d}/**/*.nc", recursive=True)), use_cftime=True)
        years = np.array([t.year for t in ds.time.values])
        ts = ds["ts"].values.astype(np.float64)
        base = ts[(years >= 1850) & (years <= 1900)].mean(0)
        stack = np.stack([ts[(years >= a) & (years <= b)].mean(0) - base for a, b in PERIODS.values()])
        hpx, _, _ = remap_reg_to_healpix(stack[None, :, None], ds["lon"].values, ds["lat"].values)
        for i, period in enumerate(PERIODS):
            res[f"{m}|{period}"] = hpx[0, i, 0]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


nor = noresm_maps()
truth = {p: np.mean([nor[f"{m}|{p}"] for m in MEM], 0) for p in PERIODS}
runs = {}
for label, (tag, seeds) in GROUPS.items():
    for s in seeds:
        folder = Path(sorted(glob.glob(str(root / f"{tag}_seed{s}" / "VALID_AUG_100*")))[0])
        aer, ctrl = rollout_maps(folder, "custom-aeronly"), rollout_maps(folder, "custom-ctrl1850")
        runs[(label, s)] = {p: aer[p] - ctrl[p] for p in PERIODS}

rows = [["period", "run", "seed", "pattern correlation with NorESM"] + list(REGIONS)]
for p in PERIODS:
    for m in MEM:
        rows.append([p, "NorESM2-LM hist-aer", m, ""] + [f"{nor[f'{m}|{p}'][r].mean():.2f}" for r in REGIONS.values()])
    rows.append([p, "NorESM2-LM hist-aer", "mean of 3", ""] + [f"{truth[p][r].mean():.2f}" for r in REGIONS.values()])
    for (label, s), maps in runs.items():
        c = np.corrcoef(maps[p], truth[p])[0, 1]
        rows.append([p, label, s, f"{c:.2f}"] + [f"{maps[p][r].mean():.2f}" for r in REGIONS.values()])
with open(out / f"pattern_aerosol_only_numbers{SUFFIX}.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows:
    print(" | ".join(str(x) for x in r))
print("\nshare of NorESM's cooling that the model reaches (group mean over seeds), per region:")
for p in PERIODS:
    for g, (_, seeds) in GROUPS.items():
        gm = np.mean([runs[(g, s)][p] for s in seeds], 0)
        print(f"  {p} {g:24s} " + "  ".join(f"{k.split(' (')[0].split(',')[0]} {gm[r].mean() / truth[p][r].mean():.2f}"
                                             for k, r in REGIONS.items()))
print("\nchange from 1970-89 to 1995-2014 (K):")
first, last = list(PERIODS)
print("  NorESM2-LM mean of 3     " + "  ".join(f"{k.split(' (')[0].split(',')[0]} "
                                                 f"{(truth[last] - truth[first])[r].mean():+.2f}" for k, r in REGIONS.items()))
for g, (_, seeds) in GROUPS.items():
    gm = np.mean([runs[(g, s)][last] - runs[(g, s)][first] for s in seeds], 0)
    print(f"  {g:24s} " + "  ".join(f"{k.split(' (')[0].split(',')[0]} {gm[r].mean():+.2f}" for k, r in REGIONS.items()))
np.savez(out / f"pattern_aerosol_only_maps{SUFFIX}.npz", lat=lat, lon=lon, land=land,
         **{f"NorESM|{p}": truth[p] for p in PERIODS},
         **{f"{label}|{s}|{p}": maps[p] for (label, s), maps in runs.items() for p in PERIODS})

# ---- figure for 1995-2014: NorESM and the seed mean of each group, model minus NorESM, zonal means
P = last
labels = list(GROUPS)
group_mean = {g: np.mean([runs[(g, s)][P] for s in GROUPS[g][1]], 0) for g in labels}
ncol = 1 + len(labels)
fig = plt.figure(figsize=(5.76 * ncol, 8.6), dpi=160)
coast = list(shp.Reader(shp.natural_earth("110m", "physical", "coastline")).geometries())


def draw(m, pos, title, vmax, unit):
    hp.mollview(m, fig=fig.number, sub=pos, title="", cmap="RdBu_r", min=-vmax, max=vmax, flip="geo", cbar=False,
                notext=True, margins=(0.004, 0.13, 0.004, 0.07))
    for g in coast:
        for line in getattr(g, "geoms", [g]):
            x, y = np.asarray(line.coords).T
            hp.projplot(x, y, lonlat=True, color="#333333", lw=0.5)
    ax = plt.gca()
    ax.set_title(title, fontsize=12.5, color="#141414")
    cb = fig.colorbar(ax.get_images()[0], ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, shrink=0.6)
    cb.set_ticks(np.linspace(-vmax, vmax, 5))
    cb.set_label(unit, fontsize=10, labelpad=1)


draw(truth[P], (2, ncol, 1), f"NorESM2-LM aerosol-only run:\nchange by {P}", 2, "K")
for i, g in enumerate(labels):
    draw(group_mean[g], (2, ncol, 2 + i), f"model {g}\n(mean of {len(GROUPS[g][1])} seeds)", 2, "K")
    draw(group_mean[g] - truth[P], (2, ncol, ncol + 2 + i), f"model {g}\nminus NorESM2-LM", 2, "K")
ax = fig.add_subplot(2, ncol, ncol + 1)
edges = np.linspace(-90, 90, 19)
mid = 0.5 * (edges[:-1] + edges[1:])
zonal = lambda m: np.array([m[(lat >= a) & (lat < b)].mean() for a, b in zip(edges[:-1], edges[1:])])  # noqa: E731
COLS = COLORS or ["#AA3377", "#0072B2", "#009E73", "#D55E00", "#E69F00"]
zm = np.array([zonal(nor[f"{m}|{P}"]) for m in MEM])
ax.fill_betweenx(mid, zm.min(0), zm.max(0), color="#bbbbbb", alpha=0.6, lw=0, label="NorESM2-LM, range of 3 members")
ax.plot(zonal(truth[P]), mid, color="black", lw=3.2, label="NorESM2-LM, mean of 3 members")
for c, g in zip(COLS, labels):
    for s in GROUPS[g][1]:
        ax.plot(zonal(runs[(g, s)][P]), mid, color=c, lw=1.6, label=f"model {g}" if s == GROUPS[g][1][0] else None)
ax.axvline(0, color="#555555", lw=0.8)
ax.set_xlabel("temperature change [K], mean around each latitude", fontsize=11)
ax.set_ylabel("latitude", fontsize=11)
ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
ax.grid(alpha=0.3)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(-0.02, 1.01))
ax.set_position([0.2 / ncol, 0.09, 0.62 / ncol, 0.36])
fig.savefig(out / f"pattern_aerosol_only{SUFFIX}.png", facecolor="white")
print("wrote", out / f"pattern_aerosol_only{SUFFIX}.png")
