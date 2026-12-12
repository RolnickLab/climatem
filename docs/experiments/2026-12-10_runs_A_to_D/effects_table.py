"""
Effect of each forcing in ssp370 for runs A, B, D (seeds 1 and 2) at four training lengths.

Effect = global mean temperature of the last 10 years of the ssp370 rollout with the inputs as they are, minus the
same with one input held at its first month (CO2, CH4, both gases) or with the aerosol maps held at their first year.
Reads the gmst_<run>_s<seed>_<length>k.npz files written by scripts/evaluate_4xco2_rollout.py and the summary.csv
files, and writes effects_table.csv next to this script.

Usage: python effects_table.py
"""

import csv
from pathlib import Path

import numpy as np

X = Path(__file__).parent
LAST = slice(-120, None)
RUNS, SEEDS, LENGTHS = ["A", "B", "D"], [1, 2], [260, 300, 360, 400]
HELD = {"co2": "custom-co2fix", "ch4": "custom-ch4fix", "both": "custom-bothfix", "aerosol": "ssp370_frozenaer"}


def last_decade(scenario, name):
    f = X / f"eval_{scenario}" / f"gmst_{name}.npz"
    return np.load(f)["pred_monthly"][LAST].mean(axis=0) if f.exists() else None


def summary(scenario):
    with open(X / f"eval_{scenario}" / "summary.csv") as f:
        return {r["run"]: r for r in csv.DictReader(f)}


four_x, ssp = summary("abrupt-4xCO2"), summary("ssp370")
rows = []
for run in RUNS:
    for seed in SEEDS:
        for length in LENGTHS:
            name = f"{run}_s{seed}_{length}k"
            asis = last_decade("ssp370", name)
            row = {"run": run, "seed": seed, "thousand_iterations": length,
                   "4xco2_warming_y41-50_K": float(four_x[name]["pred_K_y41-50"]),
                   "ssp370_warming_y41-50_K": float(ssp[name]["pred_K_y41-50"]),
                   "ssp370_yearly_error_K": float(ssp[name]["rmse_annual_K"])}
            for key, scenario in HELD.items():
                held = last_decade(scenario, name)
                row[f"effect_{key}_K"] = "" if held is None else round(float(asis.mean() - held.mean()), 3)
            rows.append(row)
with open(X / "effects_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{'run':10s} {'4xCO2':>6s} {'ssp370':>7s} {'error':>6s} {'CO2':>6s} {'CH4':>6s} {'both':>6s} {'aerosol':>8s}")
for r in rows:
    fmt = lambda v: f"{v:+.2f}" if v != "" else "  -  "  # noqa: E731
    print(f"{r['run']}_s{r['seed']}_{r['thousand_iterations']}k "
          f"{r['4xco2_warming_y41-50_K']:6.2f} {r['ssp370_warming_y41-50_K']:7.2f} {r['ssp370_yearly_error_K']:6.2f} "
          f"{fmt(r['effect_co2_K']):>6s} {fmt(r['effect_ch4_K']):>6s} {fmt(r['effect_both_K']):>6s} "
          f"{fmt(r['effect_aerosol_K']):>8s}")
