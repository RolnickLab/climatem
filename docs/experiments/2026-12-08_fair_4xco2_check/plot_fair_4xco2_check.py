"""Julien's question (2026-12-07): were the models also tested against FaIR under abrupt 4xCO2?

Draws global-mean warming over the 85 years of the abrupt-4xCO2 rollout for
  - NorESM2-LM itself (the held-out run; never trained on),
  - FaIR's 3-layer ocean with our NorESM2-LM fit (historical + SSPs only), driven by a 4xCO2 step (5.35 ln 4 W m-2),
  - Shan's baseline and the attention model (both have to learn the timing themselves),
  - the attention model that gets FaIR's ocean answer as an input (three seeds; timing given, strength learned).
All model curves come from rollouts already evaluated in the older experiment folders.

Usage (repo root): python plot_fair_4xco2_check.py <params.json of a model trained with the ocean input>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from climatem.data_loader.cmip6_dataset import EBM_CO2_COEFF, ebm_surface_temperature  # noqa: E402

X = Path(__file__).parent
E = X.parent
ocean = json.load(open(sys.argv[1]))["data_params"]["global_forcing_ebm"]
YEARS = 85
step = np.full((1, YEARS * 12, 1), EBM_CO2_COEFF * np.log(4.0))
fair = ebm_surface_temperature(step, ocean, 12)[0, :, 0].reshape(YEARS, 12).mean(1)

A = E / "2026-11-24_attention_vs_baseline" / "rollouts_4xco2"
P = E / "2026-12-07_per_gas_strength" / "eval_abrupt-4xCO2"
Q = E / "2026-12-08_per_gas_with_aerosols" / "eval_abrupt-4xCO2"
load = lambda f: np.load(f)["pred_annual"][:YEARS]
noresm = np.load(A / "gmst_baseline.npz")["true_annual"][:YEARS]
curves = [
    ("Shan's model (has to learn the response)", "#D55E00", [load(A / "gmst_baseline.npz")]),
    ("attention version (has to learn the response)", "#009E73", [load(A / "gmst_B2.npz")]),
    ("warming curves as input, one strength, 3 seeds (response given)", "#0072B2", [load(P / f"gmst_shared_s{s}.npz") for s in (1, 2, 3)]),
    (
        "warming curves as input, one strength per gas, aerosol inputs, extra runs, 2 seeds",
        "#CC79A7",
        [load(Q / f"gmst_sf_aer_pergas_s{s}.npz") for s in (1, 2)],
    ),
]

yr = np.arange(1, YEARS + 1)
fig, ax = plt.subplots(figsize=(10.5, 7.2))
ax.plot(yr[: len(noresm)], noresm, color="black", lw=1.3, label="NorESM2-LM abrupt-4xCO2 (held out)")
ax.plot(yr, fair, color="0.45", lw=2.2, ls="--", label="the ocean equation, given the same CO$_2$ jump")
for label, colour, runs in curves:
    for i, r in enumerate(runs):
        ax.plot(yr[: len(r)], r, color=colour, lw=1.8, alpha=0.9, label=label if i == 0 else None)
ax.set_xlabel("years after the CO$_2$ jump")
ax.set_ylabel("global mean warming [K]")
ax.set_xlim(1, YEARS)
ax.set_ylim(0, None)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
ax.set_title("Abrupt 4xCO$_2$: models against NorESM2-LM and against the ocean equation", fontsize=12)
fig.tight_layout()
fig.savefig(X / "fair_4xco2_check.png", dpi=140)

dec = lambda a, lo, hi: float(np.mean(a[lo - 1 : hi]))
rows = [("NorESM2-LM", noresm), ("FaIR ocean, our fit", fair)] + [
    (f"{label}{' s' + str(i + 1) if len(runs) > 1 else ''}", r) for label, _, runs in curves for i, r in enumerate(runs)
]
with open(X / "fair_4xco2_check.csv", "w") as f:
    f.write("curve,year1_K,years1-10_K,years11-20_K,years41-50_K,share_of_years41-50_reached_in_year1\n")
    for name, a in rows:
        line = f"{name},{a[0]:.2f},{dec(a, 1, 10):.2f},{dec(a, 11, 20):.2f},{dec(a, 41, 50):.2f},{a[0] / dec(a, 41, 50):.2f}"
        f.write(line + "\n")
        print(line)
