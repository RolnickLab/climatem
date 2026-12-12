"""Effect of CO2 and of CH4 in the models that learn one strength per gas (7 - 9 Dec 2026), one dot per seed.

Columns 1-3 come from ../2026-12-07_per_gas_strength/per_gas_strength.csv (four ssp370 rollouts per model: inputs as
they are, CO2 held at its January-2015 value, CH4 held, both held; last 10 years). Column 4 (abrupt-4xCO2, years
41-50) is copied from the eval_abrupt-4xCO2/summary.csv files of the two per-gas experiment folders.
Usage: python plot_effect_of_each_gas.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

X = Path(__file__).parent
rows = {r["model"]: r for r in csv.DictReader(open(X.parent / "2026-12-07_per_gas_strength" / "per_gas_strength.csv"))}
GROUPS = [  # label, csv models, 4xCO2 years 41-50
    ("share of the gases fixed by the ocean equation\nno aerosol input, usual runs", ["shared, seed 1", "shared, seed 2", "shared, seed 3"], [3.02, 3.76, 3.18]),
    ("no aerosol input\nusual runs", ["per gas, seed 1", "per gas, seed 2", "per gas, seed 3"], [3.60, 4.54, 4.41]),
    ("no aerosol input\nusual runs + both extra runs", ["per gas + extra runs, no aerosols, seed 1"], [3.54]),
    ("aerosol inputs\nusual runs", ["per gas + aerosols, seed 1", "per gas + aerosols, seed 2"], [1.93, 1.34]),
    ("aerosol inputs\nusual runs + greenhouse-gas-only run", ["per gas + aerosols + GHG-only run, seed 1"], [3.14]),
    ("aerosol inputs\nusual runs + ssp370-lowNTCF", ["per gas + aerosols + lowNTCF run, seed 1"], [2.26]),
    ("aerosol inputs\nusual runs + both extra runs", ["per gas + aerosols + extra runs, seed 1", "per gas + aerosols + extra runs, seed 2"], [3.16, 3.08]),
]
PANELS = [
    ("warming from CO$_2$ [K]", "effect_co2_K", 1.58, "ocean equation", "#0072B2"),
    ("warming from CH$_4$ [K]", "effect_ch4_K", 0.22, "ocean equation", "#D55E00"),
    ("warming left when both\ngases are held [K]", "rise_both_held_K", None, None, "#7B3FA0"),
    ("abrupt-4xCO$_2$,\nyears 41-50 [K]", None, 3.06, "NorESM2-LM", "#222222"),
]

fig, axes = plt.subplots(1, 4, figsize=(13.5, 5.6), sharey=True, gridspec_kw={"wspace": 0.12})
n = len(GROUPS)
for ax, (title, key, ref, refname, colour) in zip(axes, PANELS):
    for i, (label, models, x4) in enumerate(GROUPS):
        y = n - 1 - i
        vals = x4 if key is None else [float(rows[m][key]) for m in models]
        ax.axhspan(y - 0.5, y + 0.5, color="#F4F4F4" if i % 2 == 0 else "white", zorder=0)
        ax.scatter(vals, [y] * len(vals), s=85, color=colour, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axvline(0, color="#999999", lw=0.8, zorder=1)
    if ref is not None:
        ax.axvline(ref, color=colour, lw=1.6, ls="--", zorder=2)
        ax.text(ref, n - 0.42, refname, color=colour, fontsize=9, ha="center", va="bottom")
    ax.set_title(title, fontsize=11, pad=22)
    ax.set_ylim(-0.5, n - 0.5)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(range(n))
axes[0].set_yticklabels([g[0] for g in GROUPS][::-1], fontsize=9.8)
axes[0].axhline(n - 1.5, color="#555555", lw=1.0)
for ax in axes[1:]:
    ax.axhline(n - 1.5, color="#555555", lw=1.0)
fig.text(0.012, 0.045, "One dot per trained model (seed). Top row: one learned strength for both gases. All other rows: one learned strength per gas.", fontsize=9.2, color="#444444")
fig.subplots_adjust(left=0.265, right=0.985, top=0.84, bottom=0.13)
fig.savefig(X / "effect_of_each_gas.png", dpi=150)
