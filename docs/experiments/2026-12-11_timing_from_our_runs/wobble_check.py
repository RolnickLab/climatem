"""How fast does a natural up or down of global temperature fade in the training runs?

And: if co2 heat came in at that same speed, what would happen after a jump to 4x co2?

Outside the model, on the NorESM2-LM training runs only (no abrupt-4xCO2, no ssp370), monthly global means.

Part 1 (the ups and downs themselves): in the greenhouse-gas run (hist-GHG + ssp245-GHG, no volcanoes, aerosols at
1850) the slow rise is taken out with the formula fit, and what is left is the natural up and down. Reported: how
much of an up or down is still there after 1, 3, 6, 12, 24, 60 months (its correlation with itself that much later).

Part 2 (what the model can see): the model predicts next month's z2 from its last `memory` months plus the formula.
The same thing as a plain fit:

    T(next month) = sum over the last `memory` months of r_k * T(k months back)
                    + a * ln(co2 / co2_1850) + b * (sqrt(ch4 / ch4_1850) - 1) + one constant per calendar month

co2 and ch4 are the values of the month that is predicted ("now"). After a co2 jump the warming then comes in only as
fast as the r_k let any up or down fade. The script reports how much of the final warming is there after 1, 2, 5,
10 years and the warming in years 1-10 and 41-50 after a jump to 4x (from the fitted numbers alone).

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/wobble_check.py
Writes wobble_check.csv and wobble_jump_curves.npz next to this file.
"""

import glob
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = os.path.expandvars("$SCRATCH/data/healpix_data_reducedim_4/")
MEMORIES = [1, 5, 12, 60]  # months of own past the fit may use; the model has 5


def load(pattern):
    """Monthly (global mean temperature K, co2 kg, ch4 ppb), one row per run in the file."""
    (fs,) = glob.glob(DATA + pattern + "spatial.npz")
    (fg,) = glob.glob(DATA + pattern + "global.npz")
    sp = np.load(fs)["data"][:, :, 0]
    gl = np.load(fg)["data"][:, :, :, 0, 0]
    w = np.cos(np.deg2rad(np.linspace(-90, 90, sp.shape[2])))
    return (sp.mean(-1) * w).sum(-1) / w.sum(), gl[:, :, 0], gl[:, :, 1]


t_h, co2_h, ch4_h = load("*years_1894-2000*scenarios_historical_*train+val_")  # 1850-2014
t_s, co2_s, ch4_s = load("*_scenarios_ssp126_ssp245_*train+val_")  # 2015-2100, two runs
t_g, co2_g, ch4_g = load("*_scenarios_hist-GHG+ssp245-GHG_channels*train+val_")  # 1850-2100
CO2_1850, CH4_1850 = float(co2_h[0, :12].mean()), float(ch4_h[0, :12].mean())


def shapes(co2, ch4):
    return np.log(co2 / CO2_1850), np.sqrt(ch4 / CH4_1850) - 1.0


def joined(i):
    return np.concatenate([t_h[0], t_s[i]]), np.concatenate([co2_h[0], co2_s[i]]), np.concatenate([ch4_h[0], ch4_s[i]])


groups = {
    "greenhouse-gas run": [(t_g[0], co2_g[0], ch4_g[0])],
    "usual runs": [joined(0), joined(1)],
}
groups["all three"] = groups["greenhouse-gas run"] + groups["usual runs"]
lines = []

# ---------------------------------------------------------------- part 1: the ups and downs themselves
t, co2, ch4 = groups["greenhouse-gas run"][0]
n = len(t)
month = np.arange(n) % 12
x1, x2 = shapes(co2, ch4)
X = np.concatenate([x1[:, None], x2[:, None], np.eye(12)[month]], axis=1)
coef, *_ = np.linalg.lstsq(X, t, rcond=None)
wobble = t - X @ coef
print(f"greenhouse-gas run: {n} months; size of the monthly ups and downs {wobble.std():.3f} K")


def still_there(r, lag):
    return float(np.corrcoef(r[:-lag], r[lag:])[0, 1])


LAGS = [1, 3, 6, 12, 24, 60, 120]
thirds = np.array_split(wobble, 3)
print("share of an up or down that is still there after ... months (whole run | each third of the run)")
lines.append("part 1,months later,share still there,first third,second third,last third")
for lag in LAGS:
    whole = still_there(wobble, lag)
    parts = [still_there(p, lag) for p in thirds]
    print(f"  {lag:4d} months: {whole:5.2f} | " + "  ".join(f"{p:5.2f}" for p in parts))
    lines.append(f"part 1,{lag},{whole:.3f}," + ",".join(f"{p:.3f}" for p in parts))
yearly = wobble[: n // 12 * 12].reshape(-1, 12).mean(1)
print(f"  yearly means: size {yearly.std():.3f} K; still there after 1 year {still_there(yearly, 1):.2f}, "
      f"2 years {still_there(yearly, 2):.2f}, 5 years {still_there(yearly, 5):.2f}")


# ---------------------------------------------------------------- part 2: what a model with `memory` months can see
def fit(series, memory):
    rows, target = [], []
    for k, (t, co2, ch4) in enumerate(series):
        x1, x2 = shapes(co2, ch4)
        idx = np.arange(60, len(t))  # same months for every memory length
        past = np.stack([t[idx - j] for j in range(1, memory + 1)], axis=1)
        const = np.zeros((len(idx), 12 * len(series)))
        const[np.arange(len(idx)), 12 * k + idx % 12] = 1.0
        rows.append(np.concatenate([past, x1[idx, None], x2[idx, None], const], axis=1))
        target.append(t[idx])
    X, y = np.concatenate(rows), np.concatenate(target)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    cov = np.linalg.inv(X.T @ X) * res.var() * len(y) / (len(y) - X.shape[1])
    r = coef[:memory]
    keep = float(r.sum())
    se_keep = float(np.sqrt(cov[:memory, :memory].sum()))
    return r, float(coef[memory]), float(coef[memory + 1]), keep, se_keep, float(np.sqrt((res**2).mean()))


def after_jump(r, a, months=600):
    """Warming (K) month by month after co2 jumps to 4x and stays there; the past is 0."""
    push = a * np.log(4.0)
    out = np.zeros(months + len(r))
    for i in range(len(r), months + len(r)):
        out[i] = push + float(r @ out[i - len(r) : i][::-1])
    return out[len(r) :]


print("\nfit of next month's temperature from the last `memory` months + the formula with co2 and ch4 of now")
lines.append("part 2,runs,memory (months),sum of r,its standard error,a,b,miss of next month (K),final warming at 4x (K),"
             "share after 1 year,share after 2 years,share after 5 years,share after 10 years,4x years 1-10 (K),"
             "4x years 41-50 (K)")
curves = {}
for name, series in groups.items():
    for memory in MEMORIES:
        r, a, b, keep, se, miss = fit(series, memory)
        w = after_jump(r, a)
        curves[f"{name}|{memory}"] = w
        final = a * np.log(4.0) / (1.0 - keep) if keep < 1 else float("inf")
        share = [w[12 * y - 1] / final for y in (1, 2, 5, 10)]
        print(f"  {name:19s} memory {memory:2d}: sum of r {keep:.3f} +- {se:.3f}; a {a:.4f}, b {b:+.4f}; miss {miss:.4f} K;"
              f" final 4x warming {final:5.2f} K (range from +-1 s.e.: {a * np.log(4) / (1 - keep + se):.2f} to "
              f"{a * np.log(4) / max(1 - keep - se, 1e-9):.2f});"
              f" there after 1/2/5/10 years: {share[0]:.0%} {share[1]:.0%} {share[2]:.0%} {share[3]:.0%};"
              f" years 1-10 {w[:120].mean():.2f} K, years 41-50 {w[480:600].mean():.2f} K")
        lines.append(f"part 2,{name},{memory},{keep:.4f},{se:.4f},{a:.5f},{b:.5f},{miss:.4f},{final:.3f},"
                     + ",".join(f"{s:.3f}" for s in share) + f",{w[:120].mean():.3f},{w[480:600].mean():.3f}")
(HERE / "wobble_check.csv").write_text("\n".join(lines) + "\n")
np.savez(HERE / "wobble_jump_curves.npz", **curves)  # monthly warming after a 4x jump, one curve per (runs|memory)
print("wrote", HERE / "wobble_check.csv")
