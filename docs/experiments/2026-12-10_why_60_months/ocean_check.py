"""Could training find the speeds of an ocean part from the training runs?

Check outside the model, on the NorESM2-LM training runs only (no abrupt-4xCO2, no ssp370). The formula with
an ocean part is

    heat = a * ln(co2 / co2_1850) + b * (sqrt(ch4 / ch4_1850) - 1)
    fast follows heat with speed t_fast (years), slow follows heat with speed t_slow (years)
    T    = c + s * fast + (1 - s) * slow

For every (t_fast, t_slow, s) on a grid, a, b and c are fitted by least squares to the yearly global mean
temperature. If very different speeds fit equally well, training cannot find them either.
For each fit the script also computes what it would do after a jump to 4x co2 (from the fitted numbers alone;
no abrupt-4xCO2 data is read).

Usage: python docs/experiments/2026-12-10_why_60_months/ocean_check.py
Writes ocean_check.csv next to this file.
"""

import itertools
from pathlib import Path

import numpy as np
from lag_check import CH4_1850, CO2_1850, groups

HERE = Path(__file__).resolve().parent
T_FAST = [0.25, 0.5, 1, 2, 4, 8, 16]
T_SLOW = [30, 100, 300, 1000]
SHARE = [0.2, 0.4, 0.6, 0.8, 1.0]


def follow(x, t):
    """Yearly store that closes the gap to x with speed t (years); starts at x[0] (at rest in 1850)."""
    k = 1.0 - np.exp(-1.0 / t)
    out = np.empty_like(x)
    cur = x[0]
    for i, v in enumerate(x):
        cur = cur + (v - cur) * k
        out[i] = cur
    return out


def fit(series, tf, ts, s):
    rows, target = [], []
    for k, (years, t, co2, ch4) in enumerate(series):
        cols = []
        for x in (np.log(co2 / CO2_1850), np.sqrt(ch4 / CH4_1850) - 1.0):
            cols.append(s * follow(x, tf) + (1 - s) * follow(x, ts))
        const = np.zeros((len(years), len(series)))
        const[:, k] = 1.0
        keep = years >= 1880
        rows.append(np.concatenate([np.stack(cols, 1), const], 1)[keep])
        target.append(t[keep])
    X, y = np.concatenate(rows), np.concatenate(target)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sqrt(np.mean((X @ coef - y) ** 2))), float(coef[0]), float(coef[1])


def after_jump(a, tf, ts, s, first, last):
    """Mean warming (K) in years first..last after a jump to 4x co2."""
    n = np.arange(first, last + 1) - 0.5
    return float(np.mean(a * np.log(4.0) * (s * (1 - np.exp(-n / tf)) + (1 - s) * (1 - np.exp(-n / ts)))))


lines = ["runs,t_fast (years),t_slow (years),share of fast,error of the fit (K),a,b,4x years 1-10 (K),4x years 41-50 (K)"]
for name, series in groups.items():
    res = []
    for tf, ts, s in itertools.product(T_FAST, T_SLOW, SHARE):
        if s == 1.0 and ts != T_SLOW[0]:
            continue  # no slow part: t_slow does not matter
        err, a, b = fit(series, tf, ts, s)
        res.append((err, tf, ts, s, a, b, after_jump(a, tf, ts, s, 1, 10), after_jump(a, tf, ts, s, 41, 50)))
        lines.append(f"{name},{tf},{ts},{s},{err:.4f},{a:.3f},{b:.3f},{res[-1][6]:.2f},{res[-1][7]:.2f}")
    res.sort()
    best = res[0][0]
    near = [r for r in res if r[0] <= best + 0.002]
    print(f"\n== {name}")
    print(f"best error {best:.4f} K; {len(near)} of {len(res)} settings are within 0.002 K of it")
    print("   t_fast of those:", sorted({r[1] for r in near}), "| t_slow:", sorted({r[2] for r in near}))
    print("   share of fast:", sorted({r[3] for r in near}))
    print(f"   after a 4x jump, years 1-10: {min(r[6] for r in near):.2f} to {max(r[6] for r in near):.2f} K;"
          f" years 41-50: {min(r[7] for r in near):.2f} to {max(r[7] for r in near):.2f} K")
    print("   best error for each t_fast:", "  ".join(f"{tf}y {min(r[0] for r in res if r[1] == tf):.4f}" for tf in T_FAST))
    print(f"   worst setting on the grid: {res[-1][0]:.4f} K")
(HERE / "ocean_check.csv").write_text("\n".join(lines) + "\n")
