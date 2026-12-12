"""Which mix of the model's six past gas values fits the NorESM yearly temperature best?

The model's co2 term is a * (sum of share_j * ln(co2 of age j / co2_1850)), shares >= 0 and adding up to 1.
Here the same term is fitted outside the model by least squares with shares >= 0 (training runs only).
Ages used for the six values: 60, 36 (stands for 12-59), 8 (5-11), 3 (2-4), 1 and 0 months.

Usage: python docs/experiments/2026-12-10_why_60_months/mix_check.py
"""
import glob
import os

import numpy as np
from scipy.optimize import nnls

DATA = os.path.expandvars("$SCRATCH/data/healpix_data_reducedim_4/")
AGES = [60, 36, 8, 3, 1, 0]


def load(pattern):
    (fs,) = glob.glob(DATA + pattern + "spatial.npz")
    (fg,) = glob.glob(DATA + pattern + "global.npz")
    sp = np.load(fs)["data"][:, :, 0]
    gl = np.load(fg)["data"][:, :, :, 0, 0]
    w = np.cos(np.deg2rad(np.linspace(-90, 90, sp.shape[2])))
    return (sp.mean(-1) * w).sum(-1) / w.sum(), gl[:, :, 0], gl[:, :, 1]  # monthly: temperature, co2, ch4


t_h, c_h, m_h = load("*years_1894-2000*scenarios_historical_*train+val_")
t_s, c_s, m_s = load("*_scenarios_ssp126_ssp245_*train+val_")
t_g, c_g, m_g = load("*_scenarios_hist-GHG+ssp245-GHG_channels*train+val_")
C0, M0 = float(c_h[0, :12].mean()), float(m_h[0, :12].mean())
cat = lambda a, b, i: np.concatenate([a[0], b[i]])  # noqa: E731
runs = {
    "usual runs (historical + ssp126, historical + ssp245)": [(cat(t_h, t_s, i), cat(c_h, c_s, i), cat(m_h, m_s, i)) for i in (0, 1)],
    "greenhouse gases only": [(t_g[0], c_g[0], m_g[0])],
}
runs["all three together"] = sum(runs.values(), [])


def yearly(x):
    n = len(x) // 12
    return x[: n * 12].reshape(n, 12).mean(1)


def aged(x, age):
    return np.concatenate([np.full(age, x[0]), x[: len(x) - age]]) if age else x


def design(series, with_ch4, ch4_sign):
    rows, target = [], []
    for k, (t, co2, ch4) in enumerate(series):
        cols = [yearly(aged(np.log(co2 / C0), a)) for a in AGES]
        if with_ch4:
            cols += [ch4_sign * yearly(aged(np.sqrt(ch4 / M0) - 1.0, a)) for a in AGES]
        const = np.zeros((len(cols[0]), 2 * len(series)))
        const[:, 2 * k], const[:, 2 * k + 1] = 1.0, -1.0
        X = np.concatenate([np.stack(cols, 1), const], 1)[30:]  # from 1880
        rows.append(X)
        target.append(yearly(t)[30:])
    return np.concatenate(rows), np.concatenate(target)


for name, series in runs.items():
    print(f"\n== {name}")
    X, y = design(series, False, 1)
    one = []
    for j in range(6):
        cols = [j] + list(range(6, X.shape[1]))
        coef, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None)
        one.append(np.sqrt(np.mean((X[:, cols] @ coef - y) ** 2)))
    print("   miss with ONE co2 value alone, ages", AGES, "months:", " ".join(f"{e:.4f}" for e in one))
    beta, _ = nnls(X, y)
    print("   best mix, co2 only:      shares", np.round(beta[:6] / beta[:6].sum(), 2), f"a = {beta[:6].sum():.2f}",
          f"miss {np.sqrt(np.mean((X @ beta - y) ** 2)):.4f}")
    best = None
    for sign in (1, -1):
        X, y = design(series, True, sign)
        beta, _ = nnls(X, y)
        err = np.sqrt(np.mean((X @ beta - y) ** 2))
        if best is None or err < best[0]:
            best = (err, sign, beta)
    err, sign, beta = best
    b = beta[6:12].sum()
    print("   best mix, co2 and ch4:   co2 shares", np.round(beta[:6] / max(beta[:6].sum(), 1e-12), 2), f"a = {beta[:6].sum():.2f}")
    print("                            ch4 shares", np.round(beta[6:12] / max(b, 1e-12), 2), f"b = {sign * b:+.2f}", f"miss {err:.4f}")
