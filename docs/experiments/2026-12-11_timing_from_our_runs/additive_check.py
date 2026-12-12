"""The additive equation for the global temperature, tried outside the model (proposal of 2026-12-11).

Proposal: the co2 term is a sum over look-backs, each with its own learned number,

    T(next month) = sum_{k=1..5} r_k * T(k months back)
                    + sum_j a_j * ln(co2(j months ago) / co2_1850),   j = 0, 5, 12, 30, 60, 120, 240
                    + b * (sqrt(ch4 / ch4_1850) - 1) + one constant per calendar month

plus a weight in training that makes the model spread the a_j over the look-backs instead of using one.

With a plain fit on the NorESM2-LM training runs (no abrupt-4xCO2, no ssp370) this script asks:
  part 1  fixed splits: all of co2 on one look-back, or the same number on all seven; the rest is fitted.
          Can the training runs tell these splits apart? (miss of next month, also on runs the fit has not seen)
  part 2  the proposal itself: a_j >= 0 and a penalty  weight * sum_j (a_j - mean a)^2  that pulls the seven
          numbers toward each other. weight 0 = no spreading, large weight = all seven equal.
For every case: the warming after a jump to 4x co2 that follows from the fitted numbers alone.

ch4 is read at this month only, so that the test is about the co2 look-backs.

Usage: python docs/experiments/2026-12-11_timing_from_our_runs/additive_check.py
Writes additive_check.csv and additive_curves.npz next to this file.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from wobble_check import groups, shapes

HERE = Path(__file__).resolve().parent
START = 240  # first month used, so that the 240-month look-back exists
AGES = [0, 5, 12, 30, 60, 120, 240]
K = len(AGES)
N_R = 5
N_SHARED = N_R + K + 1  # r_k, a_j, b
WEIGHTS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 100.0]
OTHER = {"greenhouse-gas run": "usual runs", "usual runs": "greenhouse-gas run"}


def design(series):
    """Columns: 5 months of own temperature | co2 at the seven look-backs | ch4 now | constants."""
    rows, target = [], []
    for k, (t, co2, ch4) in enumerate(series):
        x1, x2 = shapes(co2, ch4)
        t = t - t.mean()  # the constants of the run absorb this shift
        idx = np.arange(START, len(t))
        cols = [t[idx - j] for j in range(1, N_R + 1)] + [x1[idx - a] for a in AGES] + [x2[idx]]
        const = np.zeros((len(idx), 12 * len(series)))
        const[np.arange(len(idx)), 12 * k + idx % 12] = 1.0
        rows.append(np.concatenate([np.stack(cols, axis=1), const], axis=1))
        target.append(t[idx])
    return np.concatenate(rows), np.concatenate(target)


def fit_split(X, y, shares):
    """The seven look-backs tied to fixed shares, one free strength for co2."""
    Z = np.concatenate([X[:, :N_R], (X[:, N_R : N_R + K] @ shares)[:, None], X[:, N_R + K :]], axis=1)
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return np.concatenate([coef[:N_R], coef[N_R] * shares, coef[N_R + 1 :]])


def fit_spread(X, y, weight, positive=True):
    """Own number per look-back; optional a_j >= 0; penalty weight * n * sum_j (a_j - mean a)^2."""
    n, p = X.shape
    D = np.zeros((K, p))
    D[:, N_R : N_R + K] = np.eye(K) - 1.0 / K
    A = np.concatenate([X, np.sqrt(weight * n) * D])
    rhs = np.concatenate([y, np.zeros(K)])
    lo = np.full(p, -np.inf)
    if positive:
        lo[N_R : N_R + K] = 0.0
    return lsq_linear(A, rhs, bounds=(lo, np.full(p, np.inf)), method="bvls", tol=1e-13, max_iter=2000).x


def miss(X, y, coef):
    return float(np.sqrt(((y - X @ coef) ** 2).mean()))


def unseen_miss(coef, Xt, yt):
    """Miss on runs the fit has not seen; only their calendar-month constants are set from them."""
    part = yt - Xt[:, :N_SHARED] @ coef[:N_SHARED]
    const = Xt[:, N_SHARED:]
    part = part - const @ (const.T @ part / const.sum(0))
    return float(np.sqrt((part**2).mean()))


def after_jump(r, a, months=600):
    """Warming month by month after co2 jumps to 4x and stays (the past is 0)."""
    push = np.zeros(months)
    for aj, age in zip(a, AGES):
        push[age:] += aj * np.log(4.0)
    out = np.zeros(months + len(r))
    for i in range(months):
        out[i + len(r)] = push[i] + float(r @ out[i : i + len(r)][::-1])
    return out[len(r) :]


def one_hot(j):
    s = np.zeros(K)
    s[j] = 1.0
    return s


CASES = [(f"all on {a} months ago" if a else "all on this month", "split", one_hot(j)) for j, a in enumerate(AGES)]
CASES += [("the same number on all seven", "split", np.full(K, 1.0 / K))]
CASES += [("own numbers, any sign, no spreading weight", "free", None)]
CASES += [(f"own numbers >= 0, spreading weight {w:g}", "spread", w) for w in WEIGHTS]

data = {name: design(series) for name, series in groups.items()}
lines = ["runs,case," + ",".join(f"share on {a} months" for a in AGES) + ",sum of the co2 numbers,miss of next month (K),"
         "miss on unseen runs (K),year 1 (K),year 2 (K),year 5 (K),years 1-10 (K),years 41-50 (K),"
         "years 1-10 as share of years 41-50"]
curves = {}
for name, (X, y) in data.items():
    print(f"\n== fitted to: {name}   ({len(y)} months)")
    for label, kind, arg in CASES:
        if kind == "split":
            coef = fit_split(X, y, arg)
        elif kind == "free":
            coef = fit_spread(X, y, 0.0, positive=False)
        else:
            coef = fit_spread(X, y, arg)
        r, a = coef[:N_R], coef[N_R : N_R + K]
        yearly = after_jump(r, a).reshape(50, 12).mean(1)
        m_seen = miss(X, y, coef)
        m_unseen = unseen_miss(coef, *data[OTHER[name]]) if name in OTHER else float("nan")
        first, late = yearly[:10].mean(), yearly[40:50].mean()
        shares = a / a.sum()
        curves[f"{name}|{label}"] = yearly
        print(f"  {label:44s} a_j " + " ".join(f"{v:+.3f}" for v in a) + f" | sum {a.sum():.3f} | miss {m_seen:.4f}"
              f" unseen {m_unseen:.4f} | 4x y1/2/5 {yearly[0]:.2f} {yearly[1]:.2f} {yearly[4]:.2f}; y1-10 {first:.2f};"
              f" y41-50 {late:.2f}; ratio {first / late:.2f}")
        lines.append(f"{name},\"{label}\"," + ",".join(f"{s:.3f}" for s in shares) + f",{a.sum():.4f},{m_seen:.4f},"
                     f"{m_unseen:.4f},{yearly[0]:.3f},{yearly[1]:.3f},{yearly[4]:.3f},{first:.3f},{late:.3f},{first / late:.3f}")
(HERE / "additive_check.csv").write_text("\n".join(lines) + "\n")
print("wrote", HERE / "additive_check.csv")


# ------------------------------------------------------------------ part 3: the same additive form on its own temperature
# co2 of this month only. The model's own temperature: the last 5 months as now, plus four older look-backs, each
# with its own number. "averages": the mean temperature over 6-12, 13-30, 31-60 and 61-120 months back.
# "single months": the temperature of exactly 12, 30, 60 and 120 months back.
SPANS = [(6, 12), (13, 30), (31, 60), (61, 120)]
rng = np.random.default_rng(0)


def design_temp(series, kind):
    rows, target = [], []
    for k, (t, co2, ch4) in enumerate(series):
        x1, x2 = shapes(co2, ch4)
        t = t - t.mean()
        idx = np.arange(START, len(t))
        cols = [t[idx - j] for j in range(1, N_R + 1)]
        if kind == "averages":
            cols += [np.mean([t[idx - j] for j in range(lo, hi + 1)], axis=0) for lo, hi in SPANS]
        elif kind == "single months":
            cols += [t[idx - hi] for _, hi in SPANS]
        cols += [x1[idx], x2[idx]]
        const = np.zeros((len(idx), 12 * len(series)))
        const[np.arange(len(idx)), 12 * k + idx % 12] = 1.0
        rows.append(np.concatenate([np.stack(cols, axis=1), const], axis=1))
        target.append(t[idx])
    return np.concatenate(rows), np.concatenate(target)


def unpack_temp(coef, kind):
    """Return (number per month back, co2 strength, how many numbers are shared between runs)."""
    n_old = 0 if kind == "5 months only" else len(SPANS)
    r = np.zeros(N_R if n_old == 0 else SPANS[-1][1])
    r[:N_R] = coef[:N_R]
    for g, (lo, hi) in enumerate(SPANS[:n_old]):
        if kind == "averages":
            r[lo - 1 : hi] += coef[N_R + g] / (hi - lo + 1)
        else:
            r[hi - 1] += coef[N_R + g]
    return r, float(coef[N_R + n_old]), N_R + n_old + 2


def jump_now(r, a, months=600):
    out = np.zeros(months + len(r))
    for i in range(months):
        out[i + len(r)] = a * np.log(4.0) + float(r @ out[i : i + len(r)][::-1])
    return out[len(r) :].reshape(50, 12).mean(1)


lines3 = ["runs,own temperature the fit may use,numbers for the older look-backs,miss of next month (K),"
          "miss on unseen runs (K),year 1 (K),year 2 (K),year 5 (K),years 1-10 (K),years 1-10 low,years 1-10 high,"
          "years 41-50 (K),years 41-50 low,years 41-50 high"]
print("\nthe additive form on its own temperature (co2 of this month)")
for name, series in groups.items():
    print(f"== fitted to: {name}")
    for kind in ("5 months only", "averages", "single months"):
        X, y = design_temp(series, kind)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        cov = np.linalg.inv(X.T @ X) * res.var() * len(y) / (len(y) - X.shape[1])
        r, a, n_shared = unpack_temp(coef, kind)
        yearly = jump_now(r, a)
        draws = rng.multivariate_normal(coef, cov, size=300)
        d = np.array([jump_now(*unpack_temp(dr, kind)[:2]) for dr in draws])
        lo10, hi10 = np.percentile(d[:, :10].mean(1), [16, 84])
        lo50, hi50 = np.percentile(d[:, 40:50].mean(1), [16, 84])
        m_unseen = float("nan")
        if name in OTHER:
            Xt, yt = design_temp(groups[OTHER[name]], kind)
            part = yt - Xt[:, :n_shared] @ coef[:n_shared]
            const = Xt[:, n_shared:]
            m_unseen = float(np.sqrt(((part - const @ (const.T @ part / const.sum(0))) ** 2).mean()))
        old = coef[N_R : n_shared - 2]
        se_old = np.sqrt(np.diag(cov))[N_R : n_shared - 2]
        old_txt = " ".join(f"{v:+.3f}+-{s:.3f}" for v, s in zip(old, se_old))
        curves[f"{name}|own temperature, {kind}"] = yearly
        curves[f"{name}|own temperature, {kind}|low"] = np.percentile(d, 16, axis=0)
        curves[f"{name}|own temperature, {kind}|high"] = np.percentile(d, 84, axis=0)
        print(f"  {kind:14s} older numbers [{old_txt}] | miss {np.sqrt((res**2).mean()):.4f} unseen {m_unseen:.4f} | 4x y1/2/5 "
              f"{yearly[0]:.2f} {yearly[1]:.2f} {yearly[4]:.2f}; y1-10 {yearly[:10].mean():.2f} ({lo10:.2f} to {hi10:.2f});"
              f" y41-50 {yearly[40:50].mean():.2f} ({lo50:.2f} to {hi50:.2f})")
        lines3.append(f"{name},{kind},\"{old_txt}\",{np.sqrt((res**2).mean()):.4f},{m_unseen:.4f},{yearly[0]:.3f},"
                      f"{yearly[1]:.3f},{yearly[4]:.3f},{yearly[:10].mean():.3f},{lo10:.3f},{hi10:.3f},"
                      f"{yearly[40:50].mean():.3f},{lo50:.3f},{hi50:.3f}")
(HERE / "additive_temperature.csv").write_text("\n".join(lines3) + "\n")
np.savez(HERE / "additive_curves.npz", **curves)
print("wrote", HERE / "additive_temperature.csv")
