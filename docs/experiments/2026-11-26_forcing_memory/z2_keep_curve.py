"""What the trained global transition does with z2's own past, with and without aerosol maps.

Next z2 = h(z2 of the last 5 months) + a * (ocean answer to CO2 + CH4). This script evaluates h for a z2 history held
constant at a level z, for every trained run, and from it the ocean input E needed to hold z2 at that level:
E_hold(z) = (z - h(z)) / a. Read the other way round this is the warming the global transition settles at for a given
ocean input. Saves z2_vs_map/keep_curves.npz.

Run from the repo root: python docs/experiments/2026-11-26_forcing_memory/z2_keep_curve.py
"""
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch

from climatem.model.attention_global import AttentionTransitionGlobal

warnings.filterwarnings("ignore")
MEAN, STD = 0.12984, 1.31744
S = Path(os.environ["SCRATCH"]) / "results"
OUT = Path(__file__).parent / "z2_vs_map"
RUNS = {
    "nomaps_s1": "attention_B_noaer_ebm", "nomaps_s2": "attention_B_noaer_ebm_seed2",
    "nomaps_s3": "attention_B_noaer_ebm_seed3", "maps_s1": "attention_B_ebm_seed1",
    "maps_s3": "attention_B_ebm_seed3", "maps_s4": "attention_B_ebm_seed4",
}
levels_K = np.linspace(0.0, 4.5, 46)
res = {"levels_K": levels_K}
for name, folder in RUNS.items():
    run = Path(sorted(glob.glob(str(S / folder / "VALID_AUG_100*")))[0])
    mp = json.load(open(run / "params.json"))["model_params"]
    f = run / "model.pth" if (run / "model.pth").exists() else run / "training_results" / "model_120000.pth"
    sd = {k.replace("module.", ""): v for k, v in torch.load(f, map_location="cpu").items()}
    sub = {k[len("transition_model_global."):]: v for k, v in sd.items() if k.startswith("transition_model_global.")}
    n_tok = sub["pos_embed"].shape[0]
    tau = 5
    n_lags = (n_tok - tau) // 2
    n_layers = len({k.split(".")[2] for k in sub if k.startswith("head.0.")}) - 1
    n_hidden = sub["head.0.0.weight"].shape[0]
    m = AttentionTransitionGlobal(1, 1, tau, n_layers, n_hidden, d_y_co2=1, d_y_ch4=1,
                                  attention_dim=sub["pos_embed"].shape[1], gate=True, gate_anchor=True,
                                  n_forcing_lags=n_lags, memory_labels=["ebm"], forcing_response="ebm")
    m.load_state_dict(sub, strict=True)
    m.eval()
    a = float(sub["forcing_scale"][0, 0])
    z = torch.tensor((levels_K - MEAN) / STD, dtype=torch.float32)
    with torch.no_grad():
        hist = z[:, None, None, None].expand(-1, tau, 1, 1)
        zero = torch.zeros(len(z), n_lags, 1)
        h = m(hist, 0, 0, y_co2=zero, y_ch4=zero)[:, 0].numpy()
    h_K = h * STD + MEAN
    e_hold = (z.numpy() - h) / a  # ocean input (model units) needed to hold z2 at each level
    res[f"{name}_hK"], res[f"{name}_Ehold"], res[f"{name}_a"] = h_K, e_hold, a
    keep = np.gradient(h_K, levels_K)
    i2, i3 = np.argmin(abs(levels_K - 2.0)), np.argmin(abs(levels_K - 3.0))
    print(f"{name:10s} a={a:.3f}  next z2 with no forcing, from 2.0 K: {h_K[i2]:.3f} K, from 3.0 K: {h_K[i3]:.3f} K | "
          f"share kept per month at 2 K: {keep[i2]:.3f}, at 3 K: {keep[i3]:.3f} | "
          f"ocean input needed to hold 2 K: {e_hold[i2]:.2f}, 3 K: {e_hold[i3]:.2f}")
np.savez(OUT / "keep_curves.npz", **res)
