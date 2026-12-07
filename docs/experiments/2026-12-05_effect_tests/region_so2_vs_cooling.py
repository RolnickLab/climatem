"""an1: does NorESM stay cold over a region after the SO2 above that region has gone down again?

For each region, year by year 1930-2014, in the test where only the aerosols change:
- the SO2 input above the region (the maps the model reads), as change since 1850, scaled so that its highest
  5-year mean is 1;
- the temperature change in NorESM2-LM (aerosol-only run hist-aer, 3 members, relative to 1850-1900);
- the temperature change in the model (rollout with the historical aerosol maps minus rollout with the 1850 maps).

Writes region_so2_vs_cooling.png (1728 x 590, fits a slide), region_so2_vs_cooling.csv; with --regions=ocean the
land of Europe and North America is drawn next to the ocean at the same latitudes (files end in _ocean).

Usage: python region_so2_vs_cooling.py <results root> <statistics .npy> <CMIP6 root with DAMIP/hist-aer>
           <aerosol-only scenario .npz> <1850 scenario .npz> "label=tag:seed,seed,..."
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
from matplotlib.lines import Line2D  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402

from climatem.data_loader.healpix_remapping import remap_reg_to_healpix  # noqa: E402

X = Path(__file__).parent
# optional: --regions=ocean draws the land of Europe and North America next to the ocean at the same latitudes
WHICH = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--regions=")), "land")
# optional: --suffix=_name is added to the output file names, so a second model does not overwrite the first
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
sys.argv = [a for a in sys.argv if not a.startswith(("--regions=", "--suffix="))]
OUT = "region_so2_vs_cooling" + ("" if WHICH == "land" else f"_{WHICH}") + SUFFIX
root, stats_file, cmip_root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
aer_file, ctrl_file = sys.argv[4], sys.argv[5]
label, spec = sys.argv[6].split("=")
tag, seeds = spec.split(":")[0], [int(s) for s in spec.split(":")[1].split(",")]
NSIDE, NPIX, LAGS = 16, 3072, 5
YEARS = np.arange(1930, 2015)  # the rollout starts in June 1929, so 1930 is its first full year
MEM = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
STD = float(np.asarray(np.load(stats_file, allow_pickle=True).item()["target"]["std"]).ravel()[0])
CACHE = X / "pattern_cache"

theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
lat, lon = 90 - np.degrees(theta), np.degrees(phi)
lon180 = ((lon + 180) % 360) - 180
land_geom = prep(unary_union(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries())))
land = np.array([land_geom.contains(Point(lo, la)) for lo, la in zip(lon180, lat)])
REGIONS = {
    "Europe and North America (land, 30-65N)": land & (lat > 30) & (lat < 65) & (lon180 > -130) & (lon180 < 40),
    "South and East Asia (land, 5-45N)": land & (lat > 5) & (lat < 45) & (lon180 > 65) & (lon180 < 125),
    "whole globe": np.ones(NPIX, bool),
}
if WHICH == "ocean":
    REGIONS = {
        "Europe and North America (land, 30-65N)": REGIONS["Europe and North America (land, 30-65N)"],
        "ocean at the same latitudes (30-65N)": ~land & (lat > 30) & (lat < 65),
        "northern ocean, tropics included (0-65N)": ~land & (lat > 0) & (lat < 65),
    }


def monthly_maps(windows):
    """(steps, 1, 6, npix), step t = months t..t+5 -> one map per month, (steps + 5, npix)."""
    w = np.asarray(windows, dtype=np.float64)
    return np.concatenate([w[:, 0, 0], w[-1, 0, 1:]])


def so2_change():
    """Annual-mean SO2 input minus the 1850 input, per pixel, for 1930-2014."""
    hist = monthly_maps(np.load(aer_file)["all_so2"])  # months from January 1929
    base = monthly_maps(np.load(ctrl_file)["all_so2"])  # the 12 months of 1850, repeated
    d = (hist - base)[12 : 12 + 12 * len(YEARS)]
    return d.reshape(len(YEARS), 12, NPIX).mean(1)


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


def noresm_annual():
    """Per member: annual-mean surface temperature 1930-2014 minus the member's 1850-1900 mean, on the pixels."""
    cache = CACHE / "noresm_hist_aer_annual.npy"
    if cache.exists():
        return np.load(cache)
    res = []
    for m in MEM:
        d = cmip_root / "DAMIP" / "NCC" / "NorESM2-LM" / "hist-aer" / m / "Amon" / "ts" / "gn"
        ds = xr.open_mfdataset(sorted(glob.glob(f"{d}/**/*.nc", recursive=True)), use_cftime=True)
        yrs = np.array([t.year for t in ds.time.values])
        ts = ds["ts"].values.astype(np.float64)
        base = ts[(yrs >= 1850) & (yrs <= 1900)].mean(0)
        ann = np.stack([ts[yrs == y].mean(0) - base for y in YEARS])
        hpx, _, _ = remap_reg_to_healpix(ann[None, :, None], ds["lon"].values, ds["lat"].values)
        res.append(hpx[0, :, 0])
    res = np.stack(res)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, res)
    return res


smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="valid")  # noqa: E731
so2, nor = so2_change(), noresm_annual()
model = {}
for s in seeds:
    folder = Path(sorted(glob.glob(str(root / f"{tag}_seed{s}" / "VALID_AUG_100*")))[0])
    model[s] = rollout_annual(folder, "custom-aeronly") - rollout_annual(folder, "custom-ctrl1850")

INK, ORANGE, GREY = "#141414", "#D55E00", "#6b6b6b"
STYLES = ["-", (0, (1, 1.5)), (0, (6, 1.6, 1.2, 1.6))]
fig, axes = plt.subplots(2, len(REGIONS), figsize=(17.28, 5.9), dpi=200, sharex=True,
                         gridspec_kw={"height_ratios": [1.0, 1.7]})
xs = YEARS[2:-2]
rows = [["region", "quantity", "1970-89", "1995-2014", "change"]]
a, b = slice(1970 - 1930, 1990 - 1930), slice(1995 - 1930, 2015 - 1930)
for j, (name, mask) in enumerate(REGIONS.items()):
    top, bot = axes[0, j], axes[1, j]
    s_reg = smooth(so2[:, mask].mean(1))
    scale = s_reg.max()
    top.plot(xs, s_reg / scale, color=GREY, lw=2.6)
    top.fill_between(xs, 0, s_reg / scale, color=GREY, alpha=0.18, lw=0)
    peak = xs[np.argmax(s_reg)]
    top.axvline(peak, color=GREY, lw=1.0, ls=(0, (2, 2)))
    bot.axvline(peak, color=GREY, lw=1.0, ls=(0, (2, 2)))
    top.set_ylim(0, 1.12)
    top.set_title(name, fontsize=14, color=INK)
    members = [nor[m][:, mask].mean(1) for m in range(len(MEM))]
    lo, hi = np.min([smooth(m) for m in members], 0), np.max([smooth(m) for m in members], 0)
    truth = np.mean(members, 0)
    bot.fill_between(xs, lo, hi, color="#bbbbbb", alpha=0.6, lw=0)
    bot.plot(xs, smooth(truth), color="black", lw=3.2)
    for s, ls in zip(seeds, STYLES):
        bot.plot(xs, smooth(model[s][:, mask].mean(1)), color=ORANGE, lw=2.3, ls=ls)
    bot.axhline(0, color="#555555", lw=0.8)
    bot.set_xlabel("year", fontsize=12)
    sr = so2[:, mask].mean(1) / scale
    rows.append([name, "SO2 above the region (1 = highest 5-year mean)", f"{sr[a].mean():.2f}", f"{sr[b].mean():.2f}",
                 f"{sr[b].mean() - sr[a].mean():+.2f}"])
    rows.append([name, "NorESM2-LM temperature change (K)", f"{truth[a].mean():.2f}", f"{truth[b].mean():.2f}",
                 f"{truth[b].mean() - truth[a].mean():+.2f}"])
    for s in seeds:
        v = model[s][:, mask].mean(1)
        rows.append([name, f"model {label}, seed {s}, temperature change (K)", f"{v[a].mean():.2f}",
                     f"{v[b].mean():.2f}", f"{v[b].mean() - v[a].mean():+.2f}"])
    rows.append([name, "year with the most SO2", str(peak), "", ""])
axes[0, 0].set_ylabel("SO$_2$ above\nthe region\n(1 = highest)", fontsize=11.5)
axes[1, 0].set_ylabel("temperature change from\naerosols alone [K]", fontsize=11.5)
for ax in axes.ravel():
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
handles = [
    Line2D([], [], color=GREY, lw=2.6, label="SO$_2$ above the region"),
    Line2D([], [], color=GREY, lw=1.0, ls=(0, (2, 2)), label="year with the most SO$_2$"),
    Line2D([], [], color="black", lw=3.2, label="NorESM2-LM aerosol-only run (grey band: its 3 members)"),
    Line2D([], [], color=ORANGE, lw=2.3, label="model, one line per seed"),
]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(X / f"{OUT}.png", facecolor="white")
with open(X / f"{OUT}.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for r in rows:
    print(" | ".join(r))
print("wrote", X / f"{OUT}.png")
