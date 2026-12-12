"""Do the volcanic eruptions inside the historical run show how fast the temperature answers a push?

Outside the model, on the NorESM2-LM historical run only (1850-2014, monthly global means; no abrupt-4xCO2, no
ssp370). The volcano input is the CMIP6 record of volcanic dust in the stratosphere (optical depth at 550 nm,
IACETH, the record the CMIP6 models were given for the historical run; copy from NASA GISS,
https://data.giss.nasa.gov/modelforce/strataer/, file tau_reff_CMIP6.v3.nc), as a global mean.

Part 1: the fit the model could make, with and without the volcano record:

    T(next month) = sum over the last 5 months of r_k * T(k months back)
                    + a * ln(co2/co2_1850) + b * (sqrt(ch4/ch4_1850) - 1) + c * dust + one constant per calendar month

    All three pushes are the values of the predicted month. The r_k decide how fast any push comes in or fades.

Part 2: is that speed right for a push from outside? The fit is repeated with extra terms for the dust of 6, 12,
    24 and 36 months earlier. If the speed of the natural ups and downs were wrong for the eruptions, these extra
    terms would improve the fit.

Part 3: the same question the other way round. All three pushes come in with one common speed (a store that closes
    the gap to the push with time constant t), no r_k. Reported: the miss of the fit for each t, with and without
    the volcano record.

Part 4: the cooling after the four largest eruptions (1883, 1902, 1963, 1991), NorESM against the fit of part 1.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/volcano_check.py
Writes volcano_check.csv and volcano_composite.npz next to this file.
"""

import os
from pathlib import Path

import numpy as np
import xarray as xr
from wobble_check import CH4_1850, CO2_1850, ch4_h, co2_h, t_h

HERE = Path(__file__).resolve().parent
DUST = os.path.expandvars("$SCRATCH/data/volcanic_cmip6/tau_reff_CMIP6.v3.nc")
MEMORY = 5

ds = xr.open_dataset(DUST, decode_times=False)
lb = np.deg2rad(ds["lat_bnds"].values)
w = np.abs(np.sin(lb[:, 1]) - np.sin(lb[:, 0]))
dust = ((ds["tau"].values * w).sum(1) / w.sum())[:1980]  # 1850-01 .. 2014-12
t = t_h[0]
n = len(t)
assert n == 1980 and not np.isnan(dust).any()
x_co2 = np.log(co2_h[0] / CO2_1850)
x_ch4 = np.sqrt(ch4_h[0] / CH4_1850) - 1.0
year = 1850 + np.arange(n) / 12.0
lines = []


def ols(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    cov = np.linalg.inv(X.T @ X) * res.var() * len(y) / (len(y) - X.shape[1])
    return coef, np.sqrt(np.diag(cov)), float(np.sqrt((res**2).mean())), cov


# ------------------------------------------------------------------ part 1 and 2
idx = np.arange(60, n)
past = np.stack([t[idx - j] for j in range(1, MEMORY + 1)], axis=1)
months = np.eye(12)[idx % 12]
base = [past, x_co2[idx, None], x_ch4[idx, None]]
X0 = np.concatenate(base + [months], axis=1)
X1 = np.concatenate(base + [dust[idx, None], months], axis=1)
EXTRA = [6, 12, 24, 36]
X2 = np.concatenate(base + [dust[idx, None]] + [dust[idx - L, None] for L in EXTRA] + [months], axis=1)
c0, s0, m0, cov0 = ols(X0, t[idx])
c1, s1, m1, cov1 = ols(X1, t[idx])
c2, s2, m2, _ = ols(X2, t[idx])
keep0, keep1 = c0[:MEMORY].sum(), c1[:MEMORY].sum()
se0, se1 = np.sqrt(cov0[:MEMORY, :MEMORY].sum()), np.sqrt(cov1[:MEMORY, :MEMORY].sum())
print("part 1: fit of next month's temperature, historical run, 5 months of own past")
print(f"  without the dust record: sum of r {keep0:.3f} +- {se0:.3f}; a {c0[5]:.4f}, b {c0[6]:+.4f}; miss {m0:.4f} K")
print(f"  with the dust record:    sum of r {keep1:.3f} +- {se1:.3f}; a {c1[5]:.4f}, b {c1[6]:+.4f}; "
      f"c {c1[7]:.3f} +- {s1[7]:.3f} (K per unit of dust, each month); miss {m1:.4f} K")
dof = len(idx) - X2.shape[1]
f_stat = ((m1**2 - m2**2) * len(idx) / len(EXTRA)) / (m2**2 * len(idx) / dof)
print(f"part 2: with the dust of {EXTRA} months earlier as well: miss {m2:.4f} K (was {m1:.4f});")
print("  extra terms and their standard errors: " + ", ".join(f"{c2[8 + i]:+.3f} +- {s2[8 + i]:.3f}" for i in range(len(EXTRA))))
print(f"  improvement as an F value {f_stat:.2f} (4 extra terms; values above about 2.4 would be a real improvement)")
lines += ["part,quantity,value",
          f"1,sum of r without dust,{keep0:.4f}", f"1,sum of r with dust,{keep1:.4f}", f"1,c,{c1[7]:.4f}",
          f"1,c standard error,{s1[7]:.4f}", f"1,miss without dust,{m0:.5f}", f"1,miss with dust,{m1:.5f}",
          f"2,miss with earlier dust,{m2:.5f}", f"2,F value,{f_stat:.3f}"]


def run_free(r, push):
    """Temperature part caused by a push series when the r_k carry it on (starts at rest)."""
    out = np.zeros(len(push) + len(r))
    for i in range(len(push)):
        out[i + len(r)] = push[i] + float(r @ out[i : i + len(r)][::-1])
    return out[len(r):]


# what the fit of part 1 says the eruptions did to the temperature
cool = run_free(c1[:MEMORY], c1[7] * (dust - dust.min()))
for name, y0 in (("1883", 1883), ("1902", 1902), ("1963", 1963), ("1991", 1991)):
    sel = (year >= y0) & (year < y0 + 5)
    print(f"  eruption of {name}: largest cooling in the fit {cool[sel].min():.2f} K")

# ------------------------------------------------------------------ part 3: one common speed, no r_k
def follow(x, tau):
    k = 1.0 - np.exp(-1.0 / tau)
    out = np.empty_like(x)
    cur = x[0]
    for i, v in enumerate(x):
        cur = cur + (v - cur) * k
        out[i] = cur
    return out


TAUS = [1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 72, 120]
m12 = np.eye(12)[np.arange(n) % 12]
print("\npart 3: one common speed t (months) for all pushes; miss of the fit (K)")
print("   t      without dust   with dust   with dust, 1850-1932   with dust, 1933-2014")
lines.append("3,t (months),miss without dust,miss with dust,first half,second half")
res3 = []
for tau in TAUS:
    p1, p2, p3 = follow(x_co2, tau), follow(x_ch4, tau), follow(dust, tau)
    a = ols(np.concatenate([p1[:, None], p2[:, None], m12], 1), t)[2]
    b = ols(np.concatenate([p1[:, None], p2[:, None], p3[:, None], m12], 1), t)[2]
    h = n // 2
    halves = [ols(np.concatenate([p1[s, None], p2[s, None], p3[s, None], m12[s]], 1), t[s])[2]
              for s in (slice(0, h), slice(h, n))]
    res3.append((tau, a, b, *halves))
    print(f"  {tau:4d}   {a:.4f}         {b:.4f}      {halves[0]:.4f}                 {halves[1]:.4f}")
    lines.append(f"3,{tau},{a:.5f},{b:.5f},{halves[0]:.5f},{halves[1]:.5f}")
res3 = np.array(res3)
for col, label in ((1, "without dust"), (2, "with dust"), (3, "with dust, first half"), (4, "with dust, second half")):
    best = res3[:, col].min()
    near = [int(r[0]) for r in res3 if r[col] <= best + 0.0005]
    print(f"  {label}: best t {int(res3[res3[:, col].argmin(), 0])} months; within 0.0005 K of the best: {near}")

# part 3b: co2 and ch4 of now, only the dust comes in with speed t: the speed the eruptions alone ask for
print("part 3b: co2 and ch4 of now, only the dust with speed t; miss (K): "
      + "  ".join(f"{tau}: {ols(np.concatenate([x_co2[:, None], x_ch4[:, None], follow(dust, tau)[:, None], m12], 1), t)[2]:.4f}"
                  for tau in TAUS))

# ------------------------------------------------------------------ part 4: the cooling after the eruptions
Xs = np.concatenate([x_co2[:, None], x_ch4[:, None], m12], 1)
smooth = Xs @ np.linalg.lstsq(Xs, t, rcond=None)[0]  # slow rise + seasons, no dust
starts = [(1883, 8), (1902, 10), (1963, 3), (1991, 6)]  # month of the eruption (Krakatoa, Santa Maria, Agung, Pinatubo)
span = np.arange(-24, 73)
obs, fit = [], []
for y0, mth in starts:
    i0 = (y0 - 1850) * 12 + mth - 1
    o = (t - smooth)[i0 + span]
    obs.append(o - o[:24].mean())  # relative to the two years before
    f = cool[i0 + span]
    fit.append(f - f[:24].mean())
obs, fit = np.array(obs), np.array(fit)
np.savez(HERE / "volcano_composite.npz", months=span, noresm=obs, fit=fit, starts=np.array(starts))
print("\npart 4: mean over the four eruptions, temperature relative to the two years before (K)")
print("  months after the eruption:   " + "  ".join(f"{a:>3d}-{b:<3d}" for a, b in ((1, 12), (13, 24), (25, 36), (37, 48), (49, 72))))
for label, arr in (("NorESM", obs), ("fit of part 1", fit)):
    vals = [arr[:, (span >= a) & (span <= b)].mean() for a, b in ((1, 12), (13, 24), (25, 36), (37, 48), (49, 72))]
    print(f"  {label:14s}               " + "  ".join(f"{v:+7.2f}" for v in vals))
    lines.append(f"4,{label}," + ",".join(f"{v:.3f}" for v in vals))
(HERE / "volcano_check.csv").write_text("\n".join(lines) + "\n")
