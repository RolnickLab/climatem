"""For each rollout: yearly global mean in kelvin of (a) the global latent z2 and (b) the decoded temperature map.

z2 is trained to equal the normalised global mean of the map (gmst loss), so both convert to kelvin with the same
mean/std. Writes one npz per run and test into z2_vs_map/.

Run from the repo root: python docs/experiments/2026-11-26_forcing_memory/z2_vs_map_extract.py
"""
import glob
import os
from pathlib import Path

import numpy as np

MEAN, STD = 0.12984, 1.31744  # historical target statistics, see evaluate_4xco2_rollout.py
S = Path(os.environ["SCRATCH"]) / "results"
OUT = Path(__file__).parent / "z2_vs_map"
RUNS = {
    "nomaps_s1": "attention_B_noaer_ebm", "nomaps_s2": "attention_B_noaer_ebm_seed2",
    "nomaps_s3": "attention_B_noaer_ebm_seed3", "maps_s1": "attention_B_ebm_seed1",
    "maps_s3": "attention_B_ebm_seed3", "maps_s4": "attention_B_ebm_seed4",
}
TESTS = {"4x": "abrupt-4xCO2", "370": "ssp370", "370frozen": "ssp370_frozenaer"}


def annual(x):
    n = len(x) // 12 * 12
    return x[:n].reshape(-1, 12).mean(axis=1)


for name, folder in RUNS.items():
    run = sorted(glob.glob(str(S / folder / "VALID_AUG_100*")))[0]
    for test, scen in TESTS.items():
        hits = sorted(glob.glob(f"{run}/rollouts/*iter120000_{scen}"))
        if not hits:
            continue
        d = Path(hits[0])
        steps = sorted(int(Path(f).stem.split("_")[2]) for f in glob.glob(str(d / "trajectory_iteration_*_global.npy")))
        z2 = np.array([np.load(d / f"trajectory_iteration_{t}_global.npy").mean() for t in steps])
        mp = np.array([np.load(d / f"trajectory_iteration_{t}.npy").mean() for t in steps])
        gt = np.load(d / f"gt_all_y_{scen}.npz")["all_y"]
        gt = gt.reshape(gt.shape[0], -1).mean(axis=1)
        np.savez(OUT / f"{name}_{test}.npz", z2_K=annual(z2 * STD + MEAN), map_K=annual(mp * STD + MEAN),
                 true_K=annual(gt * STD + MEAN))
        print(name, test, len(steps), "months")
