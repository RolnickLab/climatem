"""Collect the runs of the 240-month global step on FaIR data into one table and one small file of yearly curves.

Reads every run folder under $SCRATCH/results/fair240 (summary.json, results.npz, and eval_tests_v2.json / .npz from
scripts/fair240_eval.py) and writes results_table.csv and curves.npz next to this file.

The effect of a gas is the rollout of a test path minus the rollout of the same path with that gas held at its
pre-industrial level.

Usage: python docs/experiments/2026-12-11_global_step_240_fair/collect.py
"""

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.path.expandvars("$SCRATCH/results/fair240"))
TESTS = ["abrupt-4xCO2", "abrupt-2xCO2", "1pctCO2", "pulse-4xCO2", "abrupt-CH4-800"]
SPANS = {"year 1": slice(0, 1), "year 2": slice(1, 2), "year 5": slice(4, 5), "years 1-10": slice(0, 10),
         "years 41-50": slice(40, 50), "years 91-100": slice(90, 100)}  # fmt: skip


def yearly(x):
    return x[..., 1:].reshape(*x.shape[:-1], 100, 12).mean(-1)


table, curves = [], {}
for run in sorted(p for p in ROOT.iterdir() if (p / "summary.json").exists()):
    s = json.loads((run / "summary.json").read_text())
    a = s["args"]
    ev = np.load(run / "eval_tests_v2.npz")
    base = np.load(run / "results.npz")
    y = {k: yearly(ev[k]) for k in ev.files}
    for name in TESTS:
        curves[f"{run.name}|{name}"] = y[f"{name}|pred"]
        curves[f"FaIR|{name}"] = y[f"{name}|truth"]
        curves[f"FaIR|{name}|p16"], curves[f"FaIR|{name}|p84"] = y[f"{name}|p16"], y[f"{name}|p84"]
    curves[f"{run.name}|attention"] = base["attention"]
    curves[f"{run.name}|paths"] = yearly(base["paths_pred"])
    curves["FaIR|paths"] = yearly(base["paths_truth"])

    slow = a.get("max_yearly_move") is not None or a.get("no_start_jump")
    row = {
        "run": run.name,
        "inputs": "last 240 months" if a["inputs"] == "240" else "used until now",
        "the step gives": "next month's temperature" if a["target"] == "level" else "the change from last month",
        "network": "4 times wider" if a["attention_dim"] > 16 else "as in the real model",
        "seed": a["seed"],
        "trained on": "slow CO2 changes only" if slow else "all paths",
        "miss of next month (K)": f"{s['miss_next_month_heldout_K']:.4f}",
        "miss when repeating last month (K)": f"{s['miss_repeating_last_month_K']:.4f}",
    }
    for span, sl in SPANS.items():
        row[f"4x {span}: model (K)"] = f"{y['abrupt-4xCO2|pred'][sl].mean():.2f}"
        row[f"4x {span}: FaIR (K)"] = f"{y['abrupt-4xCO2|truth'][sl].mean():.2f}"
    for span in ("years 1-10", "years 41-50", "years 91-100"):
        sl = SPANS[span]
        row[f"effect of CO2 at 4x {span}: model (K)"] = f"{(y['abrupt-4xCO2|pred'] - y['abrupt-4xCO2|co2_held'])[sl].mean():.2f}"
    row["4x miss over 100 years (K)"] = f"{np.sqrt(((y['abrupt-4xCO2|pred'] - y['abrupt-4xCO2|truth']) ** 2).mean()):.2f}"
    for test, spans in (("abrupt-2xCO2", ("years 1-10", "years 41-50", "years 91-100")), ("1pctCO2", ("years 41-50", "years 91-100")),
                        ("pulse-4xCO2", ("years 41-50", "years 91-100"))):  # fmt: skip
        for span in spans:
            row[f"{test} {span}: model (K)"] = f"{y[f'{test}|pred'][SPANS[span]].mean():.2f}"
            row[f"{test} {span}: FaIR (K)"] = f"{y[f'{test}|truth'][SPANS[span]].mean():.2f}"
        row[f"{test} miss over 100 years (K)"] = f"{np.sqrt(((y[f'{test}|pred'] - y[f'{test}|truth']) ** 2).mean()):.2f}"
    for span in ("years 41-50", "years 91-100"):
        sl = SPANS[span]
        row[f"effect of CH4 at 800 ppb {span}: model (K)"] = f"{(y['abrupt-CH4-800|pred'] - y['abrupt-CH4-800|ch4_held'])[sl].mean():+.3f}"
        row[f"effect of CH4 at 800 ppb {span}: FaIR (K)"] = f"{y['abrupt-CH4-800|truth'][sl].mean():+.3f}"
    row["no forcing at all: years 91-100 (K)"] = f"{y['control|pred'][90:].mean():+.3f}"
    row["rollout miss on Julien's paths used in training (K)"] = f"{s['rollout_miss_training_paths_K']:.3f}"
    row["rollout miss on Julien's paths kept out (K)"] = f"{s['rollout_miss_heldout_paths_K']:.3f}"
    for k in ("temperature", "co2", "ch4"):
        row[f"attention on {k}"] = f"{s['attention_share'][k]:.3f}"
    table.append(row)

header = list(table[0])
(HERE / "results_table.csv").write_text("\n".join([",".join(header)] + [",".join(str(r[h]) for h in header) for r in table]) + "\n")
np.savez(HERE / "curves.npz", **curves)
print("wrote", HERE / "results_table.csv", "with", len(table), "runs")
show = ["4x years 1-10: model (K)", "4x years 41-50: model (K)", "4x years 91-100: model (K)",
        "effect of CO2 at 4x years 1-10: model (K)", "effect of CO2 at 4x years 41-50: model (K)",
        "effect of CO2 at 4x years 91-100: model (K)", "4x miss over 100 years (K)",
        "effect of CH4 at 800 ppb years 41-50: model (K)", "no forcing at all: years 91-100 (K)"]  # fmt: skip
print("run | " + " | ".join(show))
for r in table:
    print(f"{r['run']:22s} | " + " | ".join(str(r[h]) for h in show))
print("FaIR: 4x " + ", ".join(f"{k.split(': ')[0][3:]} {table[0][k]}" for k in header if k.startswith("4x") and k.endswith("FaIR (K)"))
      + "; CH4 at 800 ppb years 41-50 " + table[0]["effect of CH4 at 800 ppb years 41-50: FaIR (K)"])
