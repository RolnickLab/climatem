"""aq2: which slow SO2 input, next to the SO2 above a region, can reproduce NorESM2-LM's aerosol-only cooling?

Rough check without any training. For each region the NorESM hist-aer temperature change 1930-2014 (mean of 3
members) is fitted by least squares with: the SO2 above the region alone; that plus the 3-layer ocean response to
the global-mean SO2; that plus the ocean response to the SO2 of the region's own hemisphere; the hemisphere input
alone. Printed per fit: error (K), fitted change from 1970-89 to 1995-2014, coefficients.
Rough because: SO2 only (no black carbon); the SO2 history before 1929 is a straight line from 0 in 1850; the fit
is free to pick any coefficients, the trained model is not. hist-aer is a test run, never used in training.

Usage (repo root, needs pattern_cache/noresm_hist_aer_annual.npy from region_so2_vs_cooling.py):
    python fit_slow_inputs.py <results root> <folder with aeronly.npz and ctrl1850.npz>
"""
import glob, json, os, sys, warnings
import numpy as np, healpy as hp
import cartopy.io.shapereader as shp
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep
from climatem.data_loader.cmip6_dataset import ebm_surface_temperature
warnings.filterwarnings("ignore")
ROOT, SCEN = sys.argv[1], sys.argv[2]
E = os.path.dirname(os.path.abspath(__file__))
NPIX = 3072; YEARS = np.arange(1930, 2015)
theta, phi = hp.pix2ang(16, np.arange(NPIX)); lat = 90 - np.degrees(theta); lon = ((np.degrees(phi) + 180) % 360) - 180
g = prep(unary_union(list(shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries())))
land = np.array([g.contains(Point(lo, la)) for lo, la in zip(lon, lat)])
mm = lambda w: np.concatenate([np.asarray(w, float)[:, 0, 0], np.asarray(w, float)[-1, 0, 1:]])
so2 = mm(np.load(f"{SCEN}/aeronly.npz")["all_so2"]) - mm(np.load(f"{SCEN}/ctrl1850.npz")["all_so2"])  # (1032, npix) from Jan 1929
nor = np.load(f"{E}/pattern_cache/noresm_hist_aer_annual.npy").mean(0)  # (85, npix)
ocean = json.load(open(glob.glob(f"{ROOT}/attention_B_ebm_sf_aer_seed1/VALID_AUG*/params.json")[0]))["data_params"]["global_forcing_ebm"]

def slow(mask):
    """Ocean response to the mean SO2 change over `mask`; before 1929 a straight line from 0 in 1850 (rough)."""
    s = so2[:, mask].mean(1)
    pre = np.linspace(0, s[:12].mean(), 79 * 12)
    full = np.concatenate([pre, s])[None, :, None]
    t = ebm_surface_temperature(full, ocean, 12)[0, :, 0]
    return t[79 * 12 + 12: 79 * 12 + 12 + 12 * len(YEARS)].reshape(len(YEARS), 12).mean(1)

ann = lambda mask: so2[12:12 + 12 * len(YEARS), mask].mean(1).reshape(len(YEARS), 12).mean(1)
ALL = np.ones(NPIX, bool); NH = lat > 0; SH = lat < 0
REG = {"Europe+N.America land": land & (lat > 30) & (lat < 65) & (lon > -130) & (lon < 40),
       "S+E Asia land": land & (lat > 5) & (lat < 45) & (lon > 65) & (lon < 125),
       "ocean 30-65N": ~land & (lat > 30) & (lat < 65),
       "ocean 30S-30N": ~land & (np.abs(lat) <= 30),
       "Arctic >65N": lat > 65,
       "southern hemisphere": SH,
       "globe": ALL}
slow_inputs = {"global": slow(ALL), "NH": slow(NH), "SH": slow(SH)}
a, b = slice(40, 60), slice(65, 85)
print(f"{'region':24s} {'NorESM chg':>10s} | " + " | ".join(f"{n:>26s}" for n in ("local only", "local + global slow", "local + own-hemisphere slow", "own-hemisphere slow only")))
for name, m in REG.items():
    y = nor[:, m].mean(1); loc = ann(m)
    hemi = slow_inputs["SH"] if name == "southern hemisphere" else slow_inputs["NH"] if name != "globe" else slow_inputs["global"]
    out = []
    for cols in ([loc], [loc, slow_inputs["global"]], [loc, hemi], [hemi]):
        X = np.stack(cols, 1); coef, *_ = np.linalg.lstsq(X, y, rcond=None); f = X @ coef
        out.append(f"rmse {np.sqrt(((f - y) ** 2).mean()):.2f} chg {f[b].mean() - f[a].mean():+.2f} c={'/'.join(f'{c:+.1f}' for c in coef)}")
    print(f"{name:24s} {y[b].mean() - y[a].mean():+10.2f} | " + " | ".join(f"{o:>26s}" for o in out))
print("slow inputs, 1970-89 -> 1995-2014:", {k: (round(v[a].mean(), 3), round(v[b].mean(), 3)) for k, v in slow_inputs.items()})
print("ocean response to global SO2 against the northern-hemisphere one, correlation over 1930-2014:",
      round(float(np.corrcoef(slow_inputs["global"], slow_inputs["NH"])[0, 1]), 4))
