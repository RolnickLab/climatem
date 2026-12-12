"""Cut a training set for the 240-month global step out of Julien's FaIR data.

Julien's set (generate_fair_data.py in the source folder): concentration-driven FaIR, 2000-2100 monthly (1201 values),
gases CO2, CH4, N2O. Every gas follows one of a few piecewise-linear paths (49 for CO2, 41 for CH4, 43 for N2O) and all
combinations were run: trajectory index = i_co2 * 1763 + i_ch4 * 43 + i_n2o (checked below). Every trajectory was run
with 5 FaIR parameter sets drawn at random from 500 (not recorded), so one CO2 path has 1763 * 5 = 8815 temperature
series from different "planets". Temperature starts at 0 with the gases already at the start level of their path.

This script writes one npz with
- the gas paths,
- for every CO2 path: `--per-path` randomly chosen trajectories with their 5 temperature series (training material),
- for every CO2 path: mean, median and 16 / 84 % over all 8815 series (the reference for a rollout of that path).

The source files are another user's data: run with `python -I`, pass the folder as an argument.

Usage:
    python -I scripts/fair240_prepare.py --source /network/scratch/j/julien.boussard/FAIR_climate_model \
        --out $SCRATCH/data/fair_julien_240/subset.npz
"""

import argparse
from pathlib import Path

import numpy as np

N_CO2, N_CH4, N_N2O = 49, 41, 43
BLOCK = N_CH4 * N_N2O  # trajectories per CO2 path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-path", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.source)
    tr = np.load(src / "all_trajectories.npy", mmap_mode="r")  # (n, 3, 1201): CO2 ppm, CH4 ppb, N2O ppb
    te = np.load(src / "all_scenarios_temperatures.npy", mmap_mode="r")  # (n, 1201, 5) K
    n, _, n_time = tr.shape
    assert n == N_CO2 * BLOCK and te.shape == (n, n_time, 5), (tr.shape, te.shape)

    co2_paths = np.array(tr[::BLOCK, 0, :])
    ch4_paths = np.array(tr[0:BLOCK:N_N2O, 1, :])
    n2o_paths = np.array(tr[0:N_N2O, 2, :])
    rng = np.random.default_rng(args.seed)
    for row in rng.integers(0, n, size=200):  # the index rule holds
        assert np.array_equal(tr[row, 0], co2_paths[row // BLOCK])
        assert np.array_equal(tr[row, 1], ch4_paths[(row % BLOCK) // N_N2O])
        assert np.array_equal(tr[row, 2], n2o_paths[row % N_N2O])
    print(f"index rule checked on 200 rows; {N_CO2} CO2 paths x {N_CH4} CH4 paths x {N_N2O} N2O paths, {n_time} months")

    stats = {k: np.zeros((N_CO2, n_time), dtype=np.float32) for k in ("mean", "p16", "p50", "p84", "std")}
    sel_co2, sel_ch4, sel_n2o, temps = [], [], [], []
    for i in range(N_CO2):
        chunk = np.asarray(te[i * BLOCK : (i + 1) * BLOCK])  # (1763, 1201, 5)
        flat = chunk.transpose(0, 2, 1).reshape(-1, n_time)  # (8815, 1201)
        stats["mean"][i] = flat.mean(0)
        stats["std"][i] = flat.std(0)
        stats["p16"][i], stats["p50"][i], stats["p84"][i] = np.percentile(flat, [16, 50, 84], axis=0)
        pick = np.sort(rng.choice(BLOCK, size=args.per_path, replace=False))
        temps.append(chunk[pick].astype(np.float32))
        sel_co2.append(np.full(args.per_path, i))
        sel_ch4.append(pick // N_N2O)
        sel_n2o.append(pick % N_N2O)
        print(f"co2 path {i:2d}: {co2_paths[i, 0]:7.1f} -> {co2_paths[i, -1]:7.1f} ppm; mean warming at the end "
              f"{stats['mean'][i, -1]:5.2f} K (16-84 %: {stats['p16'][i, -1]:5.2f} to {stats['p84'][i, -1]:5.2f})", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        co2_paths=co2_paths.astype(np.float32),
        ch4_paths=ch4_paths.astype(np.float32),
        n2o_paths=n2o_paths.astype(np.float32),
        sel_co2=np.concatenate(sel_co2),
        sel_ch4=np.concatenate(sel_ch4),
        sel_n2o=np.concatenate(sel_n2o),
        temps=np.concatenate(temps),  # (N_CO2 * per_path, 1201, 5)
        truth_mean=stats["mean"],
        truth_p16=stats["p16"],
        truth_p50=stats["p50"],
        truth_p84=stats["p84"],
        truth_std=stats["std"],
        baseline=np.array([co2_paths.min(), ch4_paths.min(), n2o_paths.min()], dtype=np.float32),
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
