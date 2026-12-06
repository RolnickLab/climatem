"""Global-mean aerosol input (BC, SO2) per year, in the model's normalised units, for the old and new training runs.

Reads the loader's cached arrays (scenario, month, [ts, mmrbc, so2], 96, 144) and the historical statistics.
Usage: python check_aerosol_maps.py <cache dir> <statistics .npy> <out dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

cache, stats_file, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
P = "climate_model_NorESM2-LM_num_ensembles_1_"
V = "variables_ts_co2mass_ch4global_mmrbc_so2_"
E = "_channels_last_False_seq_to_seq_True_train+val_spatial.npz"
FILES = {
    "historical": (P + "years_1600-2100_historical_years_1894-2000_" + V + "scenarios_historical" + E, 0, 1850),
    "ssp126": (P + V + "scenarios_ssp126_ssp245" + E, 0, 2015),
    "ssp245": (P + V + "scenarios_ssp126_ssp245" + E, 1, 2015),
    "hist-GHG + ssp245-GHG": (P + V + "scenarios_hist-GHG+ssp245-GHG" + E, 0, 1850),
    "ssp370-lowNTCF": (P + V + "scenarios_ssp370-lowNTCF" + E, 0, 2015),
}
stats = np.load(stats_file, allow_pickle=True).item()["spatial_forcing"]
mean, std = np.asarray(stats["mean"]).ravel(), np.asarray(stats["std"]).ravel()
print("historical statistics (BC, SO2): mean", mean, "std", std)
COL = {"historical": "#555555", "ssp126": "#56B4E9", "ssp245": "#0072B2", "hist-GHG + ssp245-GHG": "#009E73",
       "ssp370-lowNTCF": "#AA3377"}
lat = np.linspace(-90, 90, 96)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 144))
w /= w.sum()
fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=160)
res = {}
for label, (fname, s, y0) in FILES.items():
    a = np.load(cache / fname)["data"][s]  # (month, var, lat, lon)
    for k, name in ((1, "BC"), (2, "SO2")):
        gm = ((a[:, k] * w).sum((1, 2)) - mean[k - 1]) / std[k - 1]
        ann = gm.reshape(-1, 12).mean(1)
        years = y0 + np.arange(len(ann))
        res[f"{label}|{name}|years"], res[f"{label}|{name}|annual"] = years, ann
        axes[k - 1].plot(years, ann, color=COL[label], lw=2 if "GHG" in label or "low" in label else 1.3, label=label)
        print(f"{label:24s} {name:4s} first 10 y {ann[:10].mean():+.2f}  last 10 y {ann[-10:].mean():+.2f}  "
              f"min {ann.min():+.2f} max {ann.max():+.2f}")
for ax, t in zip(axes, ("Black carbon input, global mean", "SO2 input, global mean")):
    ax.set_title(t + " (0 = mean of the historical run, 1 = one standard deviation)", fontsize=10, loc="left")
    ax.set_xlabel("year")
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(out / "new_runs_aerosol_inputs.png")
np.savez(out / "aerosol_inputs.npz", **res)
print("wrote", out / "new_runs_aerosol_inputs.png")
