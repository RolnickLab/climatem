"""Can the training data tell CO2 and CH4 apart? Learned strength of each gas, and what each gas does in ssp370.

Models with ``forcing_response: ebm`` give the next z2 a term ``a * (ocean answer to CO2 + ocean answer to CH4)``:
one learned strength ``a``, so the share of each gas is fixed by the ocean model (FaIR fitted to NorESM2-LM).
With ``forcing_response_per_gas: true`` the term is ``a_CO2 * (answer to CO2) + a_CH4 * (answer to CH4)``: two
learned strengths, so the model itself has to find the share of each gas.

For every model this script reads the learned strength(s) and, from four ssp370 rollouts made with
``rollout_bf.py --custom-scenario-npz`` (labels asis, co2fix, ch4fix, bothfix), the effect of each gas in kelvin:
global mean of the last 10 years with the inputs as they are, minus the same with that gas held at its first-month
value. The ocean model's own answer for the same question is +1.58 K for CO2 and +0.22 K for CH4.

Writes per_gas_strength.csv and gmst_cache/ (monthly global means, not committed).

Usage: python per_gas_strength.py <results root> <statistics .npy> "label=folder" ...
"""

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

X = Path(__file__).parent
root, stats_file = Path(sys.argv[1]), sys.argv[2]
MODELS = [a.split("=") for a in sys.argv[3:]]
STD = float(np.asarray(np.load(stats_file, allow_pickle=True).item()["target"]["std"]).ravel()[0])
CACHE = X / "gmst_cache"
CACHE.mkdir(exist_ok=True)
LAST, FIRST = slice(-120, None), slice(0, 120)  # the last and the first 10 years of the rollout, in monthly steps
SCENARIOS = ("custom-asis", "custom-co2fix", "custom-ch4fix", "custom-bothfix")


def run_folder(folder):
    hits = sorted(glob.glob(str(root / folder / "VALID_AUG_100*")))
    if len(hits) != 1:
        raise SystemExit(f"{folder}: expected one run folder, found {len(hits)}")
    return Path(hits[0])


def strengths(run):
    """The learned strength of the ocean answer in the next z2, as (a_CO2, a_CH4); equal when one is shared."""
    files = [run / "model.pth", run / "training_results" / "model_120000.pth"]
    state = torch.load(next(f for f in files if f.exists()), map_location="cpu", weights_only=False)
    state = state if isinstance(state, dict) else state.state_dict()
    a = state["transition_model_global.forcing_scale"].flatten().tolist()
    per_gas = json.load(open(run / "params.json"))["model_params"].get("forcing_response_per_gas", False)
    return (a[0], a[1]) if per_gas else (a[0], a[0])  # shared: the second entry exists but is never used


def last_decade(run, scenario, first=False):
    """Global mean temperature of the last (or first) 10 years of a rollout (K, relative to the normalisation mean)."""
    cache = CACHE / f"{run.parent.name}_{scenario}_map.npy"
    if cache.exists():
        return float(np.load(cache)[FIRST if first else LAST].mean())
    hits = sorted(glob.glob(str(run / "rollouts" / f"*iter120000_{scenario}")))
    if len(hits) != 1:
        return None
    d = Path(hits[0])
    n = len(glob.glob(str(d / "trajectory_iteration_*_global.npy")))
    series = np.array([np.load(d / f"trajectory_iteration_{t}.npy").mean() for t in range(n)]) * STD
    np.save(cache, series)
    return float(series[FIRST if first else LAST].mean())


rows = []
for label, folder in MODELS:
    run = run_folder(folder)
    a_co2, a_ch4 = strengths(run)
    T = {sc: last_decade(run, sc) for sc in SCENARIOS}
    row = {"model": label, "strength_co2": a_co2, "strength_ch4": a_ch4, "ch4_over_co2": a_ch4 / a_co2}
    if all(v is not None for v in T.values()):
        row.update(
            effect_co2_K=T["custom-asis"] - T["custom-co2fix"],
            effect_ch4_K=T["custom-asis"] - T["custom-ch4fix"],
            effect_co2_ch4held_K=T["custom-ch4fix"] - T["custom-bothfix"],
            effect_ch4_co2held_K=T["custom-co2fix"] - T["custom-bothfix"],
            both_together_K=T["custom-asis"] - T["custom-bothfix"],
            rise_as_is_K=T["custom-asis"] - last_decade(run, "custom-asis", first=True),
            rise_both_held_K=T["custom-bothfix"] - last_decade(run, "custom-bothfix", first=True),
        )
    rows.append(row)
    print("  ".join(f"{k}={v:+.3f}" if isinstance(v, float) else f"{v}" for k, v in row.items()))

keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "model", not k.startswith("strength"), k))
with open(X / "per_gas_strength.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print("wrote", X / "per_gas_strength.csv")
