"""Rough check without any training: what split between CO2 and CH4 do the training data alone ask for?

NorESM2-LM's annual global-mean surface temperature in the training runs (historical + ssp126, historical + ssp245,
1850-2100, change from 1850-1879) is fitted by least squares with
  (a) the 3-layer ocean's answer to CO2 and to CH4, one free strength each (what the per-gas model learns);
  (b) the same plus the ocean's answer to the global-mean SO2 and to the global-mean black carbon (change from
      1850-1879), one free strength each.
A strength of 1 for a gas means "exactly the ocean model's answer". Printed: strengths, error of the fit, and the
same with the fit restricted to the years the model is trained on most (1850-2014 only, and 2015-2100 only).
Rough because the fit is free to pick any strengths and sees only global means; the trained model also has z2's own
memory and 48 local latents.

Usage (repo root): python simple_fit_training_data.py <cache folder> <params.json of an ebm model>
"""

import glob
import json
import sys

import numpy as np

from climatem.data_loader.cmip6_dataset import EBM_CH4_COEFF, EBM_CO2_COEFF, ebm_surface_temperature

D, params = sys.argv[1], json.load(open(sys.argv[2]))
ocean = params["data_params"]["global_forcing_ebm"]


def load(pattern):
    hits = sorted(glob.glob(f"{D}/{pattern}"))
    if len(hits) != 1:
        raise SystemExit(f"{pattern}: expected one file, found {len(hits)}")
    return np.load(hits[0])["data"].astype(np.float64)


hist_g = load("*scenarios_historical_channels_last*train+val_global.npz")  # (1, 1980, 2 [co2mass kg, ch4 ppb], 1, 1)
ssp_g = load("*scenarios_ssp126_ssp245_channels_last*train+val_global.npz")  # (2, 1032, 2, 1, 1)
hist_s = load("*scenarios_historical_channels_last*train+val_spatial.npz")  # (1, 1980, 3 [ts, bc, so2], 96, 144)
ssp_s = load("*scenarios_ssp126_ssp245_channels_last*train+val_spatial.npz")  # (2, 1032, 3, 96, 144)
w = np.cos(np.radians(np.linspace(-90, 90, hist_s.shape[-2])))
gm = lambda a: (a.mean(-1) * w).sum(-1) / w.sum()  # area-weighted global mean, -> (run, time, variable)
annual = lambda m: m.reshape(-1, 12).mean(1)
base = slice(0, 30)  # 1850-1879

rows = {}
for i, name in enumerate(("ssp126", "ssp245")):
    g = np.concatenate([hist_g[0, :, :, 0, 0], ssp_g[i, :, :, 0, 0]])  # (3012, 2)
    s = np.concatenate([gm(hist_s)[0], gm(ssp_s)[i]])  # (3012, 3)
    f_co2 = EBM_CO2_COEFF * np.log(g[:, 0] / ocean["co2_pi"])
    f_ch4 = EBM_CH4_COEFF * (np.sqrt(g[:, 1]) - np.sqrt(ocean["ch4_pi"]))
    e = lambda f: annual(ebm_surface_temperature(f[None, :, None], ocean, 12)[0, :, 0].astype(np.float64))
    t = annual(s[:, 0])
    bc, so2 = s[:, 1] - s[:360, 1].mean(), s[:, 2] - s[:360, 2].mean()
    rows[name] = dict(
        T=t - t[base].mean(), co2=e(f_co2), ch4=e(f_ch4), so2=e(so2 / np.abs(so2).max()), bc=e(bc / np.abs(bc).max())
    )
    print(
        f"historical + {name}: by 2091-2100 NorESM {rows[name]['T'][-10:].mean():+.2f} K, ocean's answer to CO2 "
        f"{rows[name]['co2'][-10:].mean():+.2f} K, to CH4 {rows[name]['ch4'][-10:].mean():+.2f} K"
    )

years = np.arange(1850, 2101)
# the curves themselves, for plot_simple_fit_training_data.py
np.savetxt(
    __file__.replace(".py", "_curves.csv"),
    np.concatenate([np.stack([years, np.full(251, 126 + 119 * i)] + [rows[n][k] for k in rows[n]], 1) for i, n in enumerate(rows)]),
    delimiter=",", header="year,ssp,noresm_K,ocean_co2_K,ocean_ch4_K,ocean_so2,ocean_bc", comments="", fmt="%.5g",
)
cat = lambda k, sel: np.concatenate([rows[n][k][sel] for n in rows])
for label, sel in (("1850-2100", years >= 1850), ("1850-2014 only", years <= 2014), ("2015-2100 only", years >= 2015)):
    y = cat("T", sel)
    for cols in (("co2", "ch4"), ("co2", "ch4", "so2", "bc")):
        X = np.stack([cat(k, sel) for k in cols], 1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        err = np.sqrt(((X @ coef - y) ** 2).mean())
        corr = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
        print(
            f"{label:15s} fit with {' + '.join(cols):22s}: "
            + "  ".join(f"{k} {c:+.2f}" for k, c in zip(cols, coef))
            + f"   error {err:.2f} K   (co2 and ch4 curves move together: r = {corr:+.2f})"
        )
