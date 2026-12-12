"""Why did the formula models pick the co2 value of 60 months ago?

Check outside the model, on the NorESM2-LM training runs only (no abrupt-4xCO2, no ssp370).
For each age L of the gas value, fit by least squares

    T(year) = c + a * ln(co2(year - L) / co2_1850) + b * (sqrt(ch4(year - L) / ch4_1850) - 1)

to the yearly global mean surface temperature, and report the error of the fit (K).
If older values fit better, the model's choice of its oldest value is what the data asks for.

Usage: python docs/experiments/2026-12-10_why_60_months/lag_check.py
Writes lag_check.csv and lag_check.png next to this file.
"""

import glob
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = os.path.expandvars("$SCRATCH/data/healpix_data_reducedim_4/")
LAGS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30]  # age of the gas value in years; the model's oldest value is 5
FIRST_YEAR = 1880  # same years for every age, so the errors can be compared (1850 + oldest age)


def load(pattern):
    """Return yearly (temperature K, co2 kg, ch4 ppb), one row per run in the file."""
    (fs,) = glob.glob(DATA + pattern + "spatial.npz")
    (fg,) = glob.glob(DATA + pattern + "global.npz")
    sp = np.load(fs)["data"][:, :, 0]  # (runs, months, lat, lon), surface temperature
    gl = np.load(fg)["data"][:, :, :, 0, 0]  # (runs, months, 2): co2mass, ch4global
    w = np.cos(np.deg2rad(np.linspace(-90, 90, sp.shape[2])))
    gm = (sp.mean(-1) * w).sum(-1) / w.sum()  # (runs, months)
    n = gm.shape[1] // 12
    yearly = lambda a: a[:, : n * 12].reshape(a.shape[0], n, 12).mean(2)  # noqa: E731
    return yearly(gm), yearly(gl[:, :, 0]), yearly(gl[:, :, 1])


def fit_error(series, lag, with_ch4):
    """Least-squares fit over all series together (own constant per series); return (error K, a, b)."""
    rows, target = [], []
    for k, (years, t, co2, ch4) in enumerate(series):
        keep = years >= max(FIRST_YEAR, years[0] + lag)
        idx = np.nonzero(keep)[0]
        x_co2 = np.log(co2[idx - lag] / CO2_1850)
        x_ch4 = np.sqrt(ch4[idx - lag] / CH4_1850) - 1.0
        const = np.zeros((len(idx), len(series)))
        const[:, k] = 1.0
        cols = [x_co2[:, None]] + ([x_ch4[:, None]] if with_ch4 else []) + [const]
        rows.append(np.concatenate(cols, axis=1))
        target.append(t[idx])
    X, y = np.concatenate(rows), np.concatenate(target)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    err = float(np.sqrt(np.mean((X @ coef - y) ** 2)))
    return err, float(coef[0]), (float(coef[1]) if with_ch4 else float("nan"))


# ---- data: training runs only ----
t_h, co2_h, ch4_h = load("*years_1894-2000*scenarios_historical_*train+val_")  # 1850-2014
t_s, co2_s, ch4_s = load("*_scenarios_ssp126_ssp245_*train+val_")  # 2015-2100, two runs
t_g, co2_g, ch4_g = load("*_scenarios_hist-GHG+ssp245-GHG_channels*train+val_")  # 1850-2100, aerosols at 1850
CO2_1850, CH4_1850 = float(co2_h[0, 0]), float(ch4_h[0, 0])


def joined(i):
    return (
        np.arange(1850, 1850 + t_h.shape[1] + t_s.shape[1]),
        np.concatenate([t_h[0], t_s[i]]),
        np.concatenate([co2_h[0], co2_s[i]]),
        np.concatenate([ch4_h[0], ch4_s[i]]),
    )


groups = {
    "greenhouse gases only (hist-GHG + ssp245-GHG)": [(np.arange(1850, 1850 + t_g.shape[1]), t_g[0], co2_g[0], ch4_g[0])],
    "usual runs (historical + ssp126, historical + ssp245)": [joined(0), joined(1)],
}
groups["all three together"] = sum(groups.values(), [])

lines = ["runs,gases in the fit,age of the gas value (years),error of the fit (K),a,b"]
curves = {}
for name, series in groups.items():
    for with_ch4 in (False, True):
        errs = []
        for lag in LAGS:
            err, a, b = fit_error(series, lag, with_ch4)
            errs.append(err)
            lines.append(f"{name},{'co2 + ch4' if with_ch4 else 'co2'},{lag},{err:.4f},{a:.3f},{b:.3f}")
        curves[(name, with_ch4)] = errs
        print(f"{name:55s} {'co2+ch4' if with_ch4 else 'co2    '}", " ".join(f"{e:.3f}" for e in errs))
print("ages (years):", LAGS)
(HERE / "lag_check.csv").write_text("\n".join(lines) + "\n")

# year-to-year scatter of NorESM itself, as a yardstick for "how small is a difference in error"
resid = t_g[0, :50] - np.polyval(np.polyfit(np.arange(50), t_g[0, :50], 1), np.arange(50))
print(f"year-to-year scatter of the yearly temperature, 1850-1899, greenhouse-gas run: {resid.std():.3f} K")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
colours = ["#0072B2", "#D55E00", "#009E73"]
for ax, with_ch4 in zip(axes, (False, True)):
    for (name, _), c in zip(groups.items(), colours):
        ax.plot(LAGS, curves[(name, with_ch4)], "-o", color=c, lw=2, ms=4, label=name)
    ax.axvline(5, color="0.4", lw=1)
    ax.text(5.4, ax.get_ylim()[1] if False else 0.0, "", fontsize=9)
    ax.set_title("fit with co2 only" if not with_ch4 else "fit with co2 and ch4")
    ax.set_xlabel("age of the gas value used (years)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("error of the fit to NorESM yearly temperature (K)")
for ax in axes:
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.45 * (hi - lo), hi)
    ax.text(5.3, hi - 0.06 * (hi - lo), "oldest value the model has (5 years)", fontsize=9, color="0.3", va="top")
    ax.legend(loc="lower center", fontsize=8.5, frameon=True)
fig.tight_layout()
fig.savefig(HERE / "lag_check.png", dpi=150)
print("wrote", HERE / "lag_check.png")
