"""What could a model learn about the timing if it saw 240 months of the past instead of 5? (outside the model)

Julien's proposal of 2026-12-11: attention over the past 240 months of temperature and of co2 / ch4. This script
asks, with a plain fit on the NorESM2-LM training runs (no abrupt-4xCO2, no ssp370), what the training runs can
fix in such a model:

    T(next month) = sum_k r_k * T(k months back) + sum_j c_j * ln(co2(age_j) / co2_1850)
                    + b * (sqrt(ch4 / ch4_1850) - 1) + one constant per calendar month

Variants:
    "own past N"      N months of own temperature, each month with its own number (N = 5, 60, 240); co2 of now
    "own past 240, grouped"   months 1-5 one number each, then one number for each of the groups 6-12, 13-24,
                      25-60, 61-120, 121-240 months back (fewer free numbers)
    "co2 of six ages" 5 months of own temperature; co2 of now, 1, 2, 5, 10 and 20 years ago, each with its own number

For every variant: what happens after a jump to 4x co2 (from the fitted numbers alone), with a range from the
uncertainty of the fitted numbers (300 draws, middle 68 %).

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/long_memory_check.py
Writes long_memory_check.csv and long_memory_curves.npz next to this file.
"""

from pathlib import Path

import numpy as np
from wobble_check import groups, shapes

HERE = Path(__file__).resolve().parent
START = 240  # first month used, the same for every variant
GROUPS_240 = [(6, 12), (13, 24), (25, 60), (61, 120), (121, 240)]
CO2_AGES = [0, 12, 24, 60, 120, 240]
rng = np.random.default_rng(0)


def design(series, memory, grouped, co2_ages):
    """Return X, y and a function that turns a coefficient vector into (r per month back, c per co2 age)."""
    rows, target = [], []
    n_single = 5 if grouped else memory
    for k, (t, co2, ch4) in enumerate(series):
        x1, x2 = shapes(co2, ch4)
        idx = np.arange(START, len(t))
        cols = [t[idx - j] for j in range(1, n_single + 1)]
        if grouped:
            cols += [np.mean([t[idx - j] for j in range(lo, hi + 1)], axis=0) for lo, hi in GROUPS_240]
        cols += [x1[idx - a] for a in co2_ages] + [x2[idx]]
        const = np.zeros((len(idx), 12 * len(series)))
        const[np.arange(len(idx)), 12 * k + idx % 12] = 1.0
        rows.append(np.concatenate([np.stack(cols, axis=1), const], axis=1))
        target.append(t[idx])
    n_r = n_single + (len(GROUPS_240) if grouped else 0)

    def unpack(coef):
        r = np.zeros(240 if grouped else memory)
        r[:n_single] = coef[:n_single]
        if grouped:
            for g, (lo, hi) in enumerate(GROUPS_240):
                r[lo - 1 : hi] = coef[n_single + g] / (hi - lo + 1)
        return r, coef[n_r : n_r + len(co2_ages)]

    return np.concatenate(rows), np.concatenate(target), unpack


def after_jump(r, c, co2_ages, months=600):
    """Warming month by month after co2 jumps to 4x and stays (the past is 0)."""
    push = np.zeros(months)
    for cj, age in zip(c, co2_ages):
        push[age:] += cj * np.log(4.0)
    out = np.zeros(months + len(r))
    for i in range(months):
        out[i + len(r)] = push[i] + float(r @ out[i : i + len(r)][::-1])
    return out[len(r) :]


VARIANTS = [
    ("own past 5", 5, False, [0]),
    ("own past 60", 60, False, [0]),
    ("own past 120", 120, False, [0]),
    ("own past 240", 240, False, [0]),
    ("own past 240, grouped", 240, True, [0]),
    ("co2 of six ages", 5, False, CO2_AGES),
]
lines = ["runs,variant,miss of next month (K),sum of r,its standard error,year 1 (K),year 2 (K),year 5 (K),"
         "years 1-10 (K),years 1-10 low,years 1-10 high,years 41-50 (K),years 41-50 low,years 41-50 high"]
curves = {}
for name, series in groups.items():
    print(f"\n== {name}")
    for label, memory, grouped, ages in VARIANTS:
        X, y, unpack = design(series, memory, grouped, ages)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        cov = np.linalg.inv(X.T @ X) * res.var() * len(y) / (len(y) - X.shape[1])
        r, c = unpack(coef)
        n_r = (5 + len(GROUPS_240)) if grouped else memory
        se = float(np.sqrt(cov[:n_r, :n_r].sum()))
        w = after_jump(r, c, ages)
        yearly = w.reshape(50, 12).mean(1)
        draws = rng.multivariate_normal(coef, cov, size=300)
        d = np.array([after_jump(*unpack(dr), ages).reshape(50, 12).mean(1) for dr in draws])
        lo10, hi10 = np.percentile(d[:, :10].mean(1), [16, 84])
        lo50, hi50 = np.percentile(d[:, 40:50].mean(1), [16, 84])
        curves[f"{name}|{label}"] = yearly
        curves[f"{name}|{label}|low"] = np.percentile(d, 16, axis=0)
        curves[f"{name}|{label}|high"] = np.percentile(d, 84, axis=0)
        extra = "" if len(ages) == 1 else "  co2 numbers by age: " + ", ".join(
            f"{a // 12}y {cj:+.2f}+-{sj:.2f}" for a, cj, sj in zip(ages, c, np.sqrt(np.diag(cov))[n_r : n_r + len(ages)]))
        print(f"  {label:22s} miss {np.sqrt((res**2).mean()):.4f} K; sum of r {r.sum():.3f} +- {se:.3f}; 4x year 1/2/5: "
              f"{yearly[0]:.2f} {yearly[1]:.2f} {yearly[4]:.2f} K; years 1-10 {yearly[:10].mean():.2f} ({lo10:.2f} to {hi10:.2f});"
              f" years 41-50 {yearly[40:50].mean():.2f} ({lo50:.2f} to {hi50:.2f}){extra}")
        lines.append(f"{name},{label},{np.sqrt((res**2).mean()):.4f},{r.sum():.4f},{se:.4f},{yearly[0]:.3f},{yearly[1]:.3f},"
                     f"{yearly[4]:.3f},{yearly[:10].mean():.3f},{lo10:.3f},{hi10:.3f},{yearly[40:50].mean():.3f},{lo50:.3f},{hi50:.3f}")
(HERE / "long_memory_check.csv").write_text("\n".join(lines) + "\n")
np.savez(HERE / "long_memory_curves.npz", **curves)
print("wrote", HERE / "long_memory_check.csv")


# ------------------------------------------------------------------ which memory length do the training runs prefer?
# Fit on one group of runs, then measure the miss of next month's temperature on runs the fit has not seen
# (only the 12 calendar-month constants of the unseen run are set from that run). No abrupt-4xCO2, no ssp370.
def unseen_miss(train, test, memory):
    X, y, _ = design(train, memory, False, [0])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    shared = coef[: memory + 2]  # r_k, a, b
    Xt, yt, _ = design(test, memory, False, [0])
    part = yt - Xt[:, : memory + 2] @ shared
    const = Xt[:, memory + 2 :]
    part = part - const @ (const.T @ part / const.sum(0))  # remove the mean per calendar month and run
    return float(np.sqrt((part**2).mean()))


print("\nmiss of next month's temperature (K) on runs the fit has not seen, by months of own past")
LENGTHS = [5, 12, 24, 60, 120, 240]
lines2 = ["fitted on,tested on," + ",".join(f"{m} months" for m in LENGTHS)]
for a_name, b_name in (("greenhouse-gas run", "usual runs"), ("usual runs", "greenhouse-gas run")):
    vals = [unseen_miss(groups[a_name], groups[b_name], m) for m in LENGTHS]
    print(f"  fitted on {a_name:19s} tested on {b_name:19s}: " + "  ".join(f"{m}: {v:.4f}" for m, v in zip(LENGTHS, vals)))
    lines2.append(f"{a_name},{b_name}," + ",".join(f"{v:.4f}" for v in vals))
(HERE / "long_memory_unseen.csv").write_text("\n".join(lines2) + "\n")
