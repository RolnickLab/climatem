"""ac3: where the 4xCO2 warming happens - model against NorESM2-LM, years 11-50 after quadrupling.

For every run the 4xCO2 rollout (20 particles, 3072 equal-area pixels) is averaged over particles and over the months
of years 11-50, converted to kelvin, and compared with the same average of the NorESM run (held out).
Writes pattern_4xco2_maps.npz, pattern_4xco2_numbers.csv and pattern_4xco2.png.

Usage: python pattern_4xco2.py <results root> <statistics .npy> <out dir> group=tag:seed,seed,... ...
  e.g. "without new runs=attention_B_ebm:1,3,4" "with new runs=attention_B_ebm_sf:1,3,4"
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
from shapely.geometry import Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402

# optional: --suffix=_name appends to every output file name, --colors=#hex,#hex,... sets one colour per group
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
COLORS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--colors=")), None)
sys.argv = [a for a in sys.argv if not a.startswith(("--suffix=", "--colors="))]
root, stats_file, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
GROUPS = {}
for arg in sys.argv[4:]:
    label, spec = arg.split("=")
    tag, seeds = spec.split(":")
    GROUPS[label] = (tag, [int(s) for s in seeds.split(",")])
M0, M1 = 120, 600  # months of years 11-50
NSIDE, NPIX = 16, 3072
stats = np.load(stats_file, allow_pickle=True).item()["target"]
MEAN, STD = float(np.asarray(stats["mean"]).ravel()[0]), float(np.asarray(stats["std"]).ravel()[0])

theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
lat, lon = 90 - np.degrees(theta), np.degrees(phi)
land_geom = prep(unary_union(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries())))
land = np.array([land_geom.contains(Point(((lo + 180) % 360) - 180, la)) for lo, la in zip(lon, lat)])
REGIONS = {
    "globe": np.ones(NPIX, bool),
    "land": land,
    "ocean": ~land,
    "Arctic (north of 60N)": lat > 60,
    "northern mid-latitudes (30-60N)": (lat > 30) & (lat <= 60),
    "tropics (30S-30N)": np.abs(lat) <= 30,
    "southern mid-latitudes (30-60S)": (lat < -30) & (lat >= -60),
    "Antarctic (south of 60S)": lat < -60,
}
print(f"land fraction of the pixels: {land.mean():.2f}")


def maps_of(run_folder):
    cache = out / "pattern_cache" / (run_folder.parent.name + ".npz")
    if cache.exists():
        d = np.load(cache)
        return d["pred"], d["true"]
    rdir = Path(sorted(glob.glob(str(run_folder / "rollouts" / "*_abrupt-4xCO2")))[-1])
    pred = np.zeros(NPIX)
    for t in range(M0, M1):
        a = np.load(rdir / f"trajectory_iteration_{t}.npy")
        pred += a.reshape(-1, NPIX).mean(0)
    pred = pred / (M1 - M0) * STD + MEAN
    gt = np.load(rdir / "gt_all_y_abrupt-4xCO2.npz")["all_y"].reshape(-1, NPIX)
    true = gt[M0:M1].mean(0) * STD + MEAN
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, pred=pred, true=true)
    return pred, true


truth, runs = None, {}
for label, (tag, seeds) in GROUPS.items():
    for s in seeds:
        folder = Path(sorted(glob.glob(str(root / f"{tag}_seed{s}" / "VALID_AUG_100*")))[0])
        pred, true = maps_of(folder)
        if truth is not None and np.abs(true - truth).max() > 1e-4:
            raise SystemExit("the runs do not share the same NorESM truth")
        truth = true
        runs[(label, s)] = pred

rows = []
head = ["run", "seed", "pattern correlation", "map error (K, RMSE)"] + list(REGIONS)
rows.append(["NorESM2-LM", "", "", ""] + [f"{truth[m].mean():.2f}" for m in REGIONS.values()])
for (label, s), pred in runs.items():
    r = np.corrcoef(pred, truth)[0, 1]
    rmse = np.sqrt(((pred - truth) ** 2).mean())
    rows.append([label, s, f"{r:.2f}", f"{rmse:.2f}"] + [f"{pred[m].mean():.2f}" for m in REGIONS.values()])
with open(out / f"pattern_4xco2_numbers{SUFFIX}.csv", "w", newline="") as f:
    csv.writer(f).writerows([head] + rows)
for r in [head] + rows:
    print(" | ".join(str(x) for x in r))
print("\nwarming relative to the run's own global mean (1 = same as the global mean):")
for name, pred in [(("NorESM2-LM", ""), truth)] + list(runs.items()):
    print(f"  {name[0]:24s} {name[1]!s:2s} " + "  ".join(f"{k.split(' (')[0]} {pred[m].mean() / pred.mean():.2f}"
                                                         for k, m in REGIONS.items() if k != "globe"))
np.savez(out / f"pattern_4xco2_maps{SUFFIX}.npz", truth=truth, lat=lat, lon=lon, land=land,
         **{f"{label}|{s}": p for (label, s), p in runs.items()})

# ---- figure: NorESM and the seed mean of each group, then model minus NorESM, then the zonal means
labels = list(GROUPS)
group_mean = {g: np.mean([runs[(g, s)] for s in GROUPS[g][1]], 0) for g in labels}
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
    im = ax.get_images()[0]
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, shrink=0.6)
    cb.set_ticks(np.linspace(-vmax, vmax, 5))
    cb.set_label(unit, fontsize=10, labelpad=1)


draw(truth, (2, ncol, 1), "NorESM2-LM: warming,\nyears 11-50 after 4×CO₂", 8, "K")
for i, g in enumerate(labels):
    draw(group_mean[g], (2, ncol, 2 + i), f"model {g}\n(mean of {len(GROUPS[g][1])} seeds)", 8, "K")
    draw(group_mean[g] - truth, (2, ncol, ncol + 2 + i), f"model {g}\nminus NorESM2-LM", 4, "K")
ax = fig.add_subplot(2, ncol, ncol + 1)
edges = np.linspace(-90, 90, 19)
mid = 0.5 * (edges[:-1] + edges[1:])
zonal = lambda m: np.array([m[(lat >= a) & (lat < b)].mean() for a, b in zip(edges[:-1], edges[1:])])  # noqa: E731
COLS = COLORS or ["#AA3377", "#0072B2", "#009E73", "#D55E00", "#E69F00"]
ax.plot(zonal(truth), mid, color="black", lw=3.2, label="NorESM2-LM")
for c, g in zip(COLS, labels):
    for s in GROUPS[g][1]:
        ax.plot(zonal(runs[(g, s)]), mid, color=c, lw=1.6, label=f"model {g}" if s == GROUPS[g][1][0] else None)
ax.set_xlabel("warming [K], mean around each latitude", fontsize=11)
ax.set_ylabel("latitude", fontsize=11)
ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
ax.grid(alpha=0.3)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(-0.02, 1.01))
ax.set_position([0.2 / ncol, 0.09, 0.62 / ncol, 0.36])
fig.savefig(out / f"pattern_4xco2{SUFFIX}.png", facecolor="white")
print("wrote", out / f"pattern_4xco2{SUFFIX}.png")
